"""Provider-agnostic LLM client with a content-hash cache and token accounting.

Every system in the benchmark calls `chat()`, so the comparison is fair: same
client, same model, same max_tokens. Only the *context* changes.

Providers (LLM_PROVIDER in .env):
  anthropic  - Anthropic Messages API (ANTHROPIC_API_KEY, optional ANTHROPIC_BASE_URL)
  bedrock    - AWS Bedrock Converse (AWS_BEARER_TOKEN_BEDROCK or normal AWS creds, AWS_REGION)
  openai     - any OpenAI-compatible endpoint (OPENAI_API_KEY, optional OPENAI_BASE_URL)
  claude-cli - local `claude -p` (instructor dry runs; slow, no exact token counts)
  codex-cli  - local `codex exec` (instructor dry runs; slow, no exact token counts)
  stub       - deterministic fake used by tests/test_offline.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterator

from . import config

_CACHE_FILE = config.CACHE_DIR / "llm_cache.jsonl"
_lock = threading.Lock()
_cache: dict[str, dict] | None = None


class ProviderError(RuntimeError):
    """Sanitized provider failure: response bodies can contain account identifiers."""
    def __init__(self, status_code: int, daily_limit: bool = False):
        self.status_code, self.daily_limit = status_code, daily_limit
        super().__init__(f"Provider HTTP {status_code}" + (" (daily request quota exhausted)" if daily_limit else ""))


@dataclass
class Usage:
    """Running token/latency totals. Reset per question by the benchmark.

    `seconds` is time spent inside LLM calls. Cache hits add the latency recorded when
    the answer was first generated, so a re-run reports the same latency it would have had.
    """
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_calls: int = 0
    seconds: float = 0.0
    by_tier: dict = field(default_factory=lambda: {"strong": [0, 0], "fast": [0, 0]})

    def cost_usd(self) -> float:
        total = 0.0
        for tier, (tin, tout) in self.by_tier.items():
            pin, pout = config.PRICE[tier]
            total += tin / 1e6 * pin + tout / 1e6 * pout
        return total


_local = threading.local()


def usage() -> Usage:
    """Totals for the current thread (the benchmark runs one question per thread)."""
    if not hasattr(_local, "usage"):
        _local.usage = Usage()
    return _local.usage


def reset_usage() -> Usage:
    """Return the current thread's totals and start a fresh counter."""
    old = usage()
    _local.usage = Usage()
    return old


def usage_record() -> dict:
    """Serializable cost of the current worker, including replayed cache usage."""
    u = usage()
    return {"calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "llm_seconds": u.seconds, "cost_usd": u.cost_usd()}


def index_usage(path, slugs: list[str]) -> dict:
    """Sum original per-page work, even when an index resumes from a smoke test."""
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    fields = ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
    totals = {key: sum(saved.get(slug, {}).get(key, 0) for slug in slugs) for key in fields}
    totals["usage_missing_pages"] = sum(slug not in saved for slug in slugs)
    return totals


def _merge(into: Usage, other: Usage) -> None:
    into.calls += other.calls
    into.cached_calls += other.cached_calls
    into.input_tokens += other.input_tokens
    into.output_tokens += other.output_tokens
    into.seconds += other.seconds
    for tier, (tin, tout) in other.by_tier.items():
        into.by_tier[tier][0] += tin
        into.by_tier[tier][1] += tout


def imap(fn: Callable, items: list, workers: int | None = None) -> Iterator:
    """Parallel map for LLM-bound work, yielding results in input order as they become ready
    (so callers can write each result to disk immediately). Token usage of the workers is
    added to the caller's counter."""
    from concurrent.futures import ThreadPoolExecutor

    parent = usage()

    def run(item):
        reset_usage()
        try:
            return fn(item)
        finally:
            child = reset_usage()
            with _lock:
                _merge(parent, child)

    with ThreadPoolExecutor(max_workers=workers or config.WORKERS) as pool:
        yield from pool.map(run, items)


def pmap(fn: Callable, items: list, workers: int | None = None) -> list:
    return list(imap(fn, items, workers))


def approx_tokens(text: str) -> int:
    """~4 chars per token for English docs. Good enough for relative comparisons."""
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------- cache
def _load_cache() -> dict[str, dict]:
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                loaded = {}
                if _CACHE_FILE.exists():
                    for line in _CACHE_FILE.read_text(encoding="utf-8").splitlines():
                        try:
                            row = json.loads(line)
                            loaded[row["key"]] = row
                        except (json.JSONDecodeError, KeyError):
                            continue
                # Publish only after the entire file is loaded, never a partial dictionary.
                _cache = loaded
    return _cache


def _cache_key(model: str, system: str, prompt: str, max_tokens: int) -> str:
    raw = json.dumps([model, system, prompt, max_tokens], ensure_ascii=False)
    return hashlib.md5(raw.encode()).hexdigest()


# ------------------------------------------------------------------------ providers
THINKING_FLOOR = int(os.getenv("LLM_MIN_MAX_TOKENS", "2048"))


def _anthropic(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    base = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    # No temperature/top_p: Claude 5.x models reject non-default sampling parameters (HTTP 400),
    # so repeated runs are not guaranteed to be identical. The response cache keeps reruns stable.
    # Sonnet/Haiku 5.5 think by default and thinking tokens count against max_tokens, so a small
    # cap (judge calls use 200-300) can cut the answer off. The floor applies to the request only;
    # the cache key keeps the caller's value, so cached answers stay valid.
    body = {"model": model, "max_tokens": max(max_tokens, THINKING_FLOOR),
            "system": system, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(
        base + "/v1/messages", data=json.dumps(body).encode(), method="POST",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                 "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
    return text, data["usage"]["input_tokens"], data["usage"]["output_tokens"]


def _bedrock(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    import boto3  # optional dependency, only needed for this provider

    # Claude 5.5 models on Bedrock are served through the Mantle Messages endpoint with "anthropic."
    # model IDs; older models work through Converse as below. No temperature, as in _anthropic.
    client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
    resp = client.converse(
        modelId=model, system=[{"text": system}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": max(max_tokens, THINKING_FLOOR)})
    text = "".join(c.get("text", "") for c in resp["output"]["message"]["content"])
    return text, resp["usage"]["inputTokens"], resp["usage"]["outputTokens"]


def _openai(model: str, system: str, prompt: str, max_tokens: int, response_format=None) -> tuple[str, int, int]:
    from openai import APIStatusError, OpenAI

    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None, timeout=120, max_retries=0)
    token_limit = {"max_tokens": max_tokens} if "openrouter.ai" in (os.getenv("OPENAI_BASE_URL") or "") \
        else {"max_completion_tokens": max_tokens}
    try:
        resp = client.chat.completions.create(
            model=model, **token_limit,
            **({"response_format": response_format} if response_format is not None else {}),
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    except APIStatusError as exc:
        body = str(getattr(exc, "body", "")).lower()
        daily = exc.status_code == 429 and any(x in body for x in ("per-day", "per day", "daily"))
        raise ProviderError(exc.status_code, daily_limit=daily) from None
    u = resp.usage
    return resp.choices[0].message.content or "", u.prompt_tokens, u.completion_tokens


def _claude_cli(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    # The CLI has no temperature/max_tokens flags; token counts are approximated.
    # --system-prompt replaces Claude Code's coding-agent prompt: without it the model, given no
    # context (closed_book), answers with grep tool calls over the lab folder instead of text.
    # Running in the temp dir keeps the lab's own files and instructions out of the session.
    import tempfile

    out = subprocess.run(
        ["claude", "-p", "--model", model, "--output-format", "text", "--tools", "",
         "--system-prompt", system],
        input=prompt, capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir())
    if out.returncode != 0:
        raise RuntimeError(f"claude -p failed (exit {out.returncode}): {(out.stderr or out.stdout).strip()[-400:]}")
    text = out.stdout.strip()
    return text, approx_tokens(system + prompt), approx_tokens(text)


def _codex_cli(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    import tempfile

    full = f"Follow these instructions exactly and do not use any tools.\n<system>\n{system}\n</system>\n\n{prompt}"
    with tempfile.NamedTemporaryFile("r", suffix=".txt") as last:
        out = subprocess.run(
            ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-m", model,
             "-c", "model_reasoning_effort=low", "-o", last.name, "-"],
            input=full, capture_output=True, text=True, timeout=600, cwd=tempfile.gettempdir())
        if out.returncode != 0:
            raise RuntimeError(f"codex exec failed (exit {out.returncode}): {(out.stderr or out.stdout).strip()[-400:]}")
        text = open(last.name, encoding="utf-8").read().strip()
    return text, approx_tokens(full), approx_tokens(text)


# Tests replace this with a function (system, prompt) -> str.
STUB: Callable[[str, str], str] = lambda system, prompt: "STUB"


def _stub(model: str, system: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    text = STUB(system, prompt)
    return text, approx_tokens(system + prompt), approx_tokens(text)


_PROVIDERS = {"anthropic": _anthropic, "bedrock": _bedrock, "openai": _openai,
              "claude-cli": _claude_cli, "codex-cli": _codex_cli, "stub": _stub}


# ---------------------------------------------------------------------------- API
def chat(prompt: str, system: str = "You are a helpful assistant.", tier: str = "strong",
         max_tokens: int = 1024, use_cache: bool = True, response_format=None) -> str:
    """Single-turn completion. `tier` is 'strong' or 'fast' (see .env)."""
    provider = os.getenv("LLM_PROVIDER", config.LLM_PROVIDER).lower()
    model = config.MODEL_STRONG if tier == "strong" else config.MODEL_FAST
    cache_model = f"{provider}:{model}"
    if response_format is not None:
        cache_model += ":" + json.dumps(response_format, sort_keys=True)
    key = _cache_key(cache_model, system, prompt, max_tokens)
    cache = _load_cache()
    use_cache = use_cache and os.getenv("LLM_NO_CACHE", "") != "1"
    u = usage()
    if use_cache and provider != "stub" and key in cache:
        row = cache[key]
        u.calls += 1
        u.cached_calls += 1
        u.input_tokens += row["in"]
        u.output_tokens += row["out"]
        u.by_tier[tier][0] += row["in"]
        u.by_tier[tier][1] += row["out"]
        u.seconds += row.get("sec", 0.0)   # replay the original latency so cached runs stay comparable
        return row["text"]

    fn = _PROVIDERS[provider]
    t0 = time.time()
    for attempt in range(4):
        try:
            if provider == "openai" and response_format is not None:
                text, tin, tout = fn(model, system, prompt, max_tokens, response_format=response_format)
            else:
                text, tin, tout = fn(model, system, prompt, max_tokens)
            break
        except Exception as exc:  # retry transient errors with backoff
            status = getattr(exc, "status_code", getattr(exc, "code", None))
            if attempt == 3 or provider == "stub" or status in {400, 401, 402, 403, 404, 422} \
                    or getattr(exc, "daily_limit", False):
                raise
            wait = 2 ** attempt * 3
            print(f"  [llm] {type(exc).__name__} (status={status}) -> retry in {wait}s")
            time.sleep(wait)
    sec = time.time() - t0
    u.seconds += sec
    u.calls += 1
    u.input_tokens += tin
    u.output_tokens += tout
    u.by_tier[tier][0] += tin
    u.by_tier[tier][1] += tout
    if provider != "stub":
        row = {"key": key, "text": text, "in": tin, "out": tout, "sec": round(sec, 2)}
        with _lock:
            cache[key] = row
            with _CACHE_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return text


def parse_json(text: str, default=None):
    """Extract the first JSON object/array from an LLM reply (models love prose and fences)."""
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
            return value
        except json.JSONDecodeError:
            continue
    return default
