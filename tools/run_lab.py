"""Run lab checks and experiments, then the real OpenRouter pipeline.

    python -m tools.run_lab --offline
    python -m tools.run_lab
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from kb import config


def run(*args: str) -> None:
    print("\n> python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=config.ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="no API calls; tests and retrieval measurements only")
    args = parser.parse_args()
    run("-m", "pytest", "-q")
    run("-m", "kb.experiments")
    if args.offline:
        return
    if os.getenv("LLM_PROVIDER", config.LLM_PROVIDER) == "stub":
        raise SystemExit("Configure a real provider in .env before running the full pipeline.")
    run("check_setup.py")
    # Never replace an existing full index with a partial smoke-test index on a replay.
    costs_path = config.OUT / "index_costs.json"
    costs = json.loads(costs_path.read_text(encoding="utf-8")) if costs_path.exists() else {}
    page_count = len(list(config.RAW_DIR.glob("*.md")))
    if costs.get("wiki", {}).get("pages") != page_count or not (config.WIKI_DIR / "index.md").exists():
        run("-m", "kb.compile_wiki", "--limit", "10")
    run("-m", "kb.compile_wiki")
    if costs.get("graph", {}).get("pages") != page_count or not (config.OUT / "graph.json").exists():
        run("-m", "kb.graph_build", "--limit", "10")
    run("-m", "kb.graph_build")
    run("-m", "kb.benchmark", "--systems", "flat,agentic", "--ids", "q01,q11")
    run("-m", "kb.benchmark")
    run("-m", "kb.experiments")
    from kb.experiments import benchmark_analysis
    analysis = benchmark_analysis()
    if not analysis or analysis["missing"] or analysis["errors"]:
        raise SystemExit("Benchmark is incomplete or has errors. Inspect out/bench_results.jsonl, fix, and rerun.")
    print("\nAll 150 benchmark runs completed. Review REPORT.md using the measured outputs.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
