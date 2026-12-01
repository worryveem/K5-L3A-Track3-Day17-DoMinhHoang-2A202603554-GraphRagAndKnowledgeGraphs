"""Part 4 — Enrichment + compiled wiki ("LLM wiki", Karpathy 2026).

RAG re-discovers knowledge at every question. A compiled wiki does the reading ONCE:

  1. enrich   - per page: summary, topic tags (closed vocabulary), atomic facts      (fast model)
  2. dedup    - detect near-duplicate pages (Timeline JS vs Timeline React) by shingles (no LLM)
  3. compile  - per topic: one article from the member pages' facts PLUS related facts from
                other pages, with a "Conflicts" section when sources disagree        (strong model)
  4. lint     - collect every conflict into data/wiki/_lint.md; write data/wiki/index.md

    python -m kb.compile_wiki              # build data/wiki/ (~110 fast + ~25 strong calls)
    python -m kb.compile_wiki --ask "Does PDF export need a third-party library?"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache

from . import config, llm
from .chunking import heading_chunks
from .crawl import load_pages
from .flat_rag import generate
from .retriever import BM25, Retriever, tokenize

# Closed topic vocabulary: a fixed list keeps tagging consistent across 110 pages.
TOPICS = {
    "getting-started": "installing and importing Nexus, chart basics, architecture, first chart",
    "frameworks": "using Nexus with React, Angular, Vue, plain JavaScript; component references",
    "build-typescript": "Webpack, Rollup, TypeScript declarations, UMD and ESM bundles",
    "versions-upgrading": "upgrading, release cadence, deprecation process, alpha and beta features",
    "dependencies-security": "third-party libraries, runtime dependencies, security, obfuscation",
    "data-loading": "loading and merging data, serialize, data format, Neo4j",
    "layouts": "chart.layout, organic/sequential/radial layouts, arrangements",
    "combos": "combos, opening and closing combos, arrangements inside combos",
    "styling-fonts": "node, link and combo styling, fonts, font icons, right-to-left text",
    "events-interaction": "events, handlers, user interaction",
    "rendering-performance": "WebGL and canvas rendering, performance, resizing",
    "map-mode": "map mode, Leaflet, geographic positions",
    "3d-view": "3D view, camera, perspective",
    "export": "chart.export, PDF, PNG, JPEG and SVG export, image formats, CORS",
    "graph-analysis": "graph engine, centrality measures, neighbours, self links",
    "aggregate-links": "link aggregation, aggregate links API",
    "time": "time bar, time zones, handling time",
    "timeline-component": "Nexus Timeline essentials, entities, markers, heatmap, scales, time series, data, events",
    "timeline-migration": "migrating to Timeline 2.0, removed and replaced APIs",
    "accessibility": "accessibility, keyboard, screen readers",
    "troubleshooting": "troubleshooting, coding and testing tips, asynchronous JavaScript",
    "examples": "example applications and demos",
}

NOTES_SYSTEM = """You index one documentation page of the Graph Nexus JavaScript SDK.
Reply with one JSON object and nothing else:
{"summary": "<one sentence, at most 30 words>",
 "topics": ["<1 to 3 topic ids from the list>"],
 "facts": ["<atomic fact>", ...]}
Facts: at most 10, each one self-contained sentence that names its subject (write "PDF export needs no
dependency", not "It needs none"). Keep exact API names, option names, defaults, version numbers,
limitations and requirements. Copy claims faithfully even if they look wrong."""

COMPILE_SYSTEM = """You maintain a compiled wiki about the Graph Nexus JavaScript SDK.
Write one markdown article for the given topic, using ONLY the facts provided. Every bullet ends with
its source slug(s) in square brackets, e.g. [graph-nexus-features-pdf-export].
Structure:
# <Topic title>
<2-3 sentence overview>
## Conflicts and caveats
- Compare facts from DIFFERENT pages. If two sources disagree (e.g. one says "no dependency", another
  says a library is required), write "CONFLICT: <claim A> [slug-a] vs <claim B> [slug-b]".
- Write "None found." if nothing disagrees.
  Put this section FIRST so contradictory evidence cannot be lost to the output limit.
  Every contradiction bullet MUST start with the literal label CONFLICT: and cite BOTH sources.
  Do not select an "operational reality", explain away a contradiction, or declare one source correct.
  Distinguish contradictions about the SAME component from differences between separate components.
## Key facts
- <concise bullets, prioritize exact APIs, defaults, requirements and limitations>
## How to
- <short procedural notes, if the facts support any>
## Related topics
- <topic ids>
Never invent a reconciliation that is not stated in the supplied facts. Preserve both sides."""

NOTES_FILE = config.OUT / "page_notes.json"


# ------------------------------------------------------------------- 1. enrich
def page_notes(page: dict) -> dict:
    """Summary, topics (filtered to TOPICS, default ['examples'] for example pages else
    ['getting-started']) and facts (list of str) for one page. Use the fast tier.
    Send the page as 'Title / slug / section / markdown (first ~6000 chars)' plus the topic list."""
    prompt = (f"Title: {page['title']}\nSlug: {page['slug']}\nSection: {page.get('section', '')}\n"
              f"Topics: {json.dumps(TOPICS)}\n\nMarkdown:\n{page['markdown'][:6000]}")
    value = llm.parse_json(llm.chat(prompt, system=NOTES_SYSTEM, tier="fast", max_tokens=1400))
    if not isinstance(value, dict):
        retry = prompt + "\n\nReturn strictly valid JSON: no trailing commas, no punctuation outside strings."
        value = llm.parse_json(llm.chat(retry, system=NOTES_SYSTEM, tier="fast", max_tokens=1400), default={})
    if not isinstance(value, dict):
        value = {}
    raw_topics, raw_facts = value.get("topics", []), value.get("facts", [])
    topics = list(dict.fromkeys(t for t in raw_topics if isinstance(t, str) and t in TOPICS)) \
        if isinstance(raw_topics, list) else []
    if not topics:
        topics = ["examples" if page.get("section") == "examples" else "getting-started"]
    facts = [f.strip() for f in raw_facts if isinstance(f, str) and f.strip()] \
        if isinstance(raw_facts, list) else []
    summary = value.get("summary", "")
    return {"summary": summary.strip() if isinstance(summary, str) else "",
            "topics": topics[:3], "facts": list(dict.fromkeys(facts))[:10]}


def enrich(pages: list[dict]) -> dict[str, dict]:
    cached = json.loads(NOTES_FILE.read_text(encoding="utf-8")) if NOTES_FILE.exists() else {}
    todo = [p for p in pages if p["slug"] not in cached
            or not (cached[p["slug"]].get("summary") or cached[p["slug"]].get("facts"))]
    if todo:
        usage_file = config.OUT / "page_notes_usage.json"
        saved_usage = json.loads(usage_file.read_text(encoding="utf-8")) if usage_file.exists() else {}

        def notes_with_usage(page):
            notes = page_notes(page)
            return notes, llm.usage_record()

        print(f"  enriching {len(todo)} pages with {config.WORKERS} workers ...")
        for page, (notes, record) in zip(todo, llm.imap(notes_with_usage, todo)):
            cached[page["slug"]] = notes
            saved_usage[page["slug"]] = record
            NOTES_FILE.write_text(json.dumps(cached, indent=1, ensure_ascii=False), encoding="utf-8")
            usage_file.write_text(json.dumps(saved_usage, indent=1), encoding="utf-8")
    return {p["slug"]: cached[p["slug"]] for p in pages}


# -------------------------------------------------------------------- 2. dedup
def shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def find_near_duplicates(pages: list[dict], threshold: float = 0.5) -> dict[str, str]:
    """Map each duplicate slug -> its canonical slug.

    Two pages are near-duplicates when the Jaccard similarity of their 5-word shingles is
    >= threshold. The canonical page of a pair is the one whose slug sorts first
    (so timeline-js-* wins over timeline-react-*). Compare only pages from different sections
    to keep it fast. Never map a canonical page to something else.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    ordered = sorted(pages, key=lambda p: p["slug"])
    fingerprints = {p["slug"]: shingles(p["markdown"]) for p in ordered}
    duplicates = {}
    for i, original in enumerate(ordered):
        a = original["slug"]
        if a in duplicates:
            continue
        for candidate in ordered[i + 1:]:
            b = candidate["slug"]
            if b in duplicates or original.get("section") == candidate.get("section"):
                continue
            left, right = fingerprints[a], fingerprints[b]
            union = left | right
            if union and len(left & right) / len(union) >= threshold:
                duplicates[b] = a
    return duplicates


# ------------------------------------------------------------------ 3. compile
def compile_topic(topic: str, member_facts: list[tuple[str, str]], related_facts: list[tuple[str, str]],
                  duplicates: list[tuple[str, str]]) -> str:
    """Return the markdown article for one topic (strong tier, COMPILE_SYSTEM).

    member_facts / related_facts: [(slug, fact)]. Related facts come from pages NOT tagged with this
    topic; they are what lets the compiler notice cross-page conflicts. duplicates: [(dup, canonical)].
    """
    def format_facts(facts):
        return "\n".join(f"[{slug}] {fact}" for slug, fact in facts) or "(none)"

    prompt = (f"Topic: {topic}\nScope: {TOPICS[topic]}\n\n"
              f"Member facts:\n{format_facts(member_facts)}\n\n"
              f"Related facts from other sources:\n{format_facts(related_facts)}\n\n"
              "Near-duplicate pages (do not count as independent corroboration):\n"
              + ("\n".join(f"[{dup}] duplicates [{original}]" for dup, original in duplicates) or "(none)"))
    return llm.chat(prompt, system=COMPILE_SYSTEM, tier="strong", max_tokens=2400).strip()


def build(limit: int | None = None) -> dict:
    pages = load_pages()[:limit] if limit else load_pages()
    llm.reset_usage()
    notes = enrich(pages)
    llm.reset_usage()  # note costs below come from the original per-page usage records
    dup = find_near_duplicates(pages)
    print(f"  {len(dup)} near-duplicate pages (e.g. {next(iter(dup.items()), None)})")

    # all facts, searchable, for cross-topic lookups
    all_facts = [(slug, f) for slug, n in notes.items() if slug not in dup for f in n["facts"]]
    fact_index = BM25([tokenize(f) for _, f in all_facts])

    by_topic: dict[str, list[str]] = defaultdict(list)
    for slug, n in notes.items():
        for t in n["topics"]:
            by_topic[t].append(slug)

    jobs = []
    for topic, slugs in sorted(by_topic.items()):
        members = [(s, f) for s in slugs if s not in dup for f in notes[s]["facts"]]
        query = tokenize(TOPICS[topic] + " " + " ".join(f for _, f in members)[:1500])
        related = [all_facts[i] for i, _ in fact_index.top(query, 40) if all_facts[i][0] not in slugs][:15]
        dups = [(d, c) for d, c in dup.items() if d in slugs or c in slugs]
        jobs.append((topic, members, related, dups))
    print(f"  compiling {len(jobs)} topic articles ...")
    articles = llm.pmap(lambda job: compile_topic(*job), jobs)

    for old in config.WIKI_DIR.glob("*.md"):
        old.unlink()
    for (topic, *_), text in zip(jobs, articles):
        (config.WIKI_DIR / f"{topic}.md").write_text(text + "\n", encoding="utf-8")
    lint = lint_wiki()
    index = ["# Graph Nexus wiki — index", "", "## Topics", ""]
    index += [f"- [{t}]({t}.md) — {TOPICS[t]} ({len(by_topic[t])} pages)" for t in sorted(by_topic)]
    index += ["", "## Pages", ""]
    index += [f"- {s}: {n['summary']} (topics: {', '.join(n['topics'])})"
              + (f" — duplicate of {dup[s]}" if s in dup else "") for s, n in sorted(notes.items())]
    (config.WIKI_DIR / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    u = llm.reset_usage()
    stats = {"pages": len(pages), "topics": len(jobs), "duplicates": len(dup), "conflict_lines": len(lint),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": u.seconds, "cost_usd": u.cost_usd()}
    note_usage = llm.index_usage(config.OUT / "page_notes_usage.json", [p["slug"] for p in pages])
    for key in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd"):
        stats[key] += note_usage[key]
    stats.update({"usage_missing_pages": note_usage["usage_missing_pages"],
                  "model_strong": config.MODEL_STRONG, "model_fast": config.MODEL_FAST,
                  "price": config.PRICE})
    stats["llm_seconds"], stats["cost_usd"] = round(stats["llm_seconds"], 1), round(stats["cost_usd"], 6)
    _wiki_retriever.cache_clear()
    if limit:
        print(f"  WARNING: data/wiki now covers only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.compile_wiki` without --limit before the benchmark.")
    else:
        _save_index_cost("wiki", stats)
    return stats


def lint_wiki() -> list[str]:
    """Collect explicit conflict labels, not phrases like 'no conflicting facts'."""
    conflicts = []
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name.startswith("_") or path.name == "index.md":
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.search(r"\bCONFLICT\s*:", line, flags=re.I) and line.lstrip().startswith(("-", "*")):
                conflicts.append(f"- **{path.stem}**: {line.lstrip('-* ').strip()}")
    (config.WIKI_DIR / "_lint.md").write_text("# Lint: conflicts found while compiling\n\n"
                                              + ("\n".join(conflicts) or "None found.") + "\n", encoding="utf-8")
    return conflicts


def _save_index_cost(name: str, stats: dict) -> None:
    path = config.OUT / "index_costs.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = stats
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------- 4. ask
@lru_cache(maxsize=1)
def _wiki_retriever() -> Retriever:
    pages = []
    for path in sorted(config.WIKI_DIR.glob("*.md")):
        if path.name.startswith("_") or path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        title = (re.search(r"^# (.+)$", text, re.M) or [None, path.stem])[1]
        pages.append({"slug": f"wiki:{path.stem}", "title": title, "section": "wiki", "markdown": text})
    if not pages:
        raise SystemExit("data/wiki is empty: run `python -m kb.compile_wiki` first")
    return Retriever([c for p in pages for c in heading_chunks(p)], use_embeddings=False)


def answer(question: str, k: int = 6) -> dict:
    chunks = _wiki_retriever().search(question, k)
    context = "\n\n".join(f"[{c['slug']}] {c['text']}" for c in chunks)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "wiki_pages": list(dict.fromkeys(c["slug"] for c in chunks)), "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N pages (smoke test)")
    ap.add_argument("--ask", help="answer a question from the compiled wiki")
    ap.add_argument("--lint", action="store_true", help="rebuild the conflict list without any LLM calls")
    args = ap.parse_args()
    if args.lint:
        print(f"{len(lint_wiki())} explicit conflict lines")
        sys.exit()
    if args.ask:
        out = answer(args.ask)
        print(out["answer"], "\n\nwiki:", ", ".join(out["wiki_pages"]))
        sys.exit()
    print(json.dumps(build(args.limit), indent=2))
    print(f"Wrote {config.WIKI_DIR}/index.md, _lint.md and topic articles")
