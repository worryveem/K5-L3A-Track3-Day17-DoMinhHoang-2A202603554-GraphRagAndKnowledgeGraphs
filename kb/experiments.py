"""Reproducible lab measurements; offline mode never calls an LLM.

    python -m kb.experiments
    python -m kb.experiments --ids q01,q06,q09,q11,q14

Gold pages are used only here for evaluation, never by a retrieval system.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from statistics import mean

import networkx as nx
import numpy as np

from . import config, graph_rag
from .benchmark import load_questions, measured_cost, page_recall
from .chunking import build_chunks
from .compile_wiki import find_near_duplicates, shingles
from .crawl import load_pages
from .graph_build import derived_layer, deterministic_layer
from .retriever import Retriever


def offline(ids: list[str] | None = None) -> dict:
    pages = load_pages()
    questions = [q for q in load_questions() if not ids or q["id"] in ids]
    sections = dict(sorted(Counter(p["section"] for p in pages).items()))
    sizes = sorted(pages, key=lambda p: (len(p["markdown"]), p["slug"]))
    fingerprints = {p["slug"]: shingles(p["markdown"]) for p in pages}
    duplicate_pairs = []
    for a, b in combinations(pages, 2):
        if a["section"] == b["section"]:
            continue
        left, right = fingerprints[a["slug"]], fingerprints[b["slug"]]
        union = left | right
        similarity = len(left & right) / len(union) if union else 0
        if similarity >= 0.5:
            duplicate_pairs.append({"a": a["slug"], "b": b["slug"], "jaccard": round(similarity, 4)})
    corpus = {"pages": len(pages), "sections": sections,
              "shortest": {"slug": sizes[0]["slug"], "chars": len(sizes[0]["markdown"])},
              "longest": {"slug": sizes[-1]["slug"], "chars": len(sizes[-1]["markdown"])},
              "symbols": Counter(s for p in pages for s in set(p["symbols"])).most_common(10),
              "near_duplicate_pairs": duplicate_pairs, "duplicate_map": find_near_duplicates(pages),
              "question_types": dict(Counter(q["type"] for q in questions))}
    retrieval, chunk_stats = {}, {}
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy, pages)
        retriever = Retriever(chunks, use_embeddings=False)
        lengths = [len(c["text"]) for c in chunks]
        chunk_stats[strategy] = {"count": len(chunks), "median_chars": float(np.median(lengths)),
                                 "max_chars": max(lengths)}
        for question in questions:
            found = list(dict.fromkeys(c["slug"] for c in retriever.search(question["question"], 6)))
            row = retrieval.setdefault(question["id"], {"type": question["type"], "gold": question["gold_pages"]})
            row[strategy] = {"pages": found, "recall": page_recall(found, question["gold_pages"])}
    graph = nx.MultiDiGraph()
    deterministic_layer(graph, pages)
    derived_layer(graph)
    graph_stats = {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                   "node_types": dict(Counter(d["type"] for _, d in graph.nodes(data=True))),
                   "relations": dict(Counter(d["relation"] for *_, d in graph.edges(data=True))),
                   "layers": dict(Counter(d["layer"] for *_, d in graph.edges(data=True)))}
    expansion = {}
    old_cutoff = graph_rag.HUB_DEGREE
    try:
        # A dedicated BM25-only index keeps this experiment independent of EMBED_MODEL.
        retriever = Retriever(build_chunks("heading", pages), use_embeddings=False)
        for question in questions:
            start = list(dict.fromkeys(f"page:{c['slug']}" for c in retriever.search(question["question"], 3)))
            row = {"seeds": start}
            for label, cutoff in (("cutoff", old_cutoff), ("no_cutoff", math.inf)):
                graph_rag.HUB_DEGREE = cutoff
                nodes, edges = graph_rag.expand(graph, start)
                row[label] = {"nodes": len(nodes), "edges": len(edges),
                              "pages": sorted(n[5:] for n in nodes if n.startswith("page:"))}
            expansion[question["id"]] = row
    finally:
        graph_rag.HUB_DEGREE = old_cutoff
    return {"mode": "offline; BM25 only; graph has no LLM edges", "corpus": corpus,
            "chunks": chunk_stats, "retrieval": retrieval, "graph": graph_stats, "expansion": expansion}


def benchmark_analysis() -> dict | None:
    path = config.OUT / "bench_results.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest = {(r["system"], r["id"]): r for r in rows}
    for row in latest.values():
        row["cost_usd"] = measured_cost(row)
    systems = sorted({s for s, _ in latest})
    questions = load_questions()
    expected = {(s, q["id"]) for s in ("closed_book", "flat", "agentic", "wiki", "graph", "hybrid") for q in questions}
    costs_path = config.OUT / "index_costs.json"
    costs = json.loads(costs_path.read_text(encoding="utf-8")) if costs_path.exists() else {}
    intervals, break_even = {}, {}
    rng = np.random.default_rng(42)
    for system in systems:
        if system == "flat":
            continue
        common = [q["id"] for q in questions if (system, q["id"]) in latest and ("flat", q["id"]) in latest]
        if not common:
            continue
        differences = np.array([latest[system, qid]["score"] - latest["flat", qid]["score"] for qid in common])
        samples = rng.choice(differences, size=(1000, len(common)), replace=True).mean(axis=1)
        intervals[system] = {"n": len(common), "delta": float(differences.mean()),
                             "low": float(np.quantile(samples, .025)), "high": float(np.quantile(samples, .975))}
        index = "graph" if system in {"graph", "hybrid"} else system
        if index in costs:
            saving = mean(latest["flat", qid]["cost_usd"] - latest[system, qid]["cost_usd"] for qid in common)
            complete_cost = not costs[index].get("usage_missing_pages", 0)
            break_even[system] = {"saving_per_query_usd": saving, "index_usd": costs[index]["cost_usd"],
                                  "questions": math.ceil(costs[index]["cost_usd"] / saving)
                                  if saving > 0 and complete_cost else None,
                                  "cost_complete": complete_cost}
    return {"runs": len(latest), "required_runs": len(expected),
            "missing": sorted([list(pair) for pair in expected - set(latest)]),
            "errors": [list(key) for key, row in latest.items() if row.get("error")],
            "bootstrap_vs_flat": intervals, "break_even": break_even}


def write_report(results: dict, analysis: dict | None) -> str:
    corpus, graph = results["corpus"], results["graph"]
    lines = ["# Offline lab measurements", "", results["mode"], "",
             "## Corpus", "", "| section | pages |", "|---|---:|"]
    lines += [f"| {section} | {count} |" for section, count in corpus["sections"].items()]
    lines += ["", f"Shortest: `{corpus['shortest']['slug']}` ({corpus['shortest']['chars']} chars).",
              f"Longest: `{corpus['longest']['slug']}` ({corpus['longest']['chars']} chars).",
              f"Near-duplicate cross-section pairs: {len(corpus['near_duplicate_pairs'])}; "
              f"canonical duplicate map: {len(corpus['duplicate_map'])} pages.", "",
              "## Chunk retrieval", "", "Top-6 chunks; recall uses unique gold pages. Unanswerable = n/a.", "",
              "| id | type | fixed recall | heading recall |", "|---|---|---:|---:|"]
    def fmt(value):
        return "n/a" if value is None else f"{value:.1%}"
    for qid, row in results["retrieval"].items():
        lines.append(f"| {qid} | {row['type']} | {fmt(row['fixed']['recall'])} | {fmt(row['heading']['recall'])} |")
    for strategy in ("fixed", "heading"):
        recalls = [r[strategy]["recall"] for r in results["retrieval"].values() if r[strategy]["recall"] is not None]
        lines.append(f"\n{strategy}: mean page recall {fmt(mean(recalls) if recalls else None)}; "
                     f"{results['chunks'][strategy]['count']} chunks.")
    lines += ["", "## Graph without LLM", "", f"{graph['nodes']} nodes; {graph['edges']} edges.", "",
              "| relation | edges |", "|---|---:|"]
    lines += [f"| {relation} | {count} |" for relation, count in sorted(graph["relations"].items())]
    lines += ["", "## Hub cutoff ablation (2 hops, BM25 page seeds)", "",
              "| id | nodes with cutoff | nodes without cutoff |", "|---|---:|---:|"]
    lines += [f"| {qid} | {row['cutoff']['nodes']} | {row['no_cutoff']['nodes']} |"
              for qid, row in results["expansion"].items()]
    lines += ["", "These are retrieval/structure measurements, not answer accuracy or LLM evaluation."]
    if analysis:
        lines += ["", "## Actual benchmark analysis", "", f"Runs: {analysis['runs']}/{analysis['required_runs']}; "
                  f"missing: {len(analysis['missing'])}; errors: {len(analysis['errors'])}.", "",
                  "Paired bootstrap: 1,000 resamples, seed 42; a 95% interval containing zero is inconclusive.", "",
                  "| system vs flat | paired questions | mean delta | 95% interval |", "|---|---:|---:|---|"]
        for system, row in analysis["bootstrap_vs_flat"].items():
            lines.append(f"| {system} | {row['n']} | {row['delta']:+.1%} | [{row['low']:+.1%}, {row['high']:+.1%}] |")
        lines += ["", "Break-even: ceil(index cost / saving per query); unavailable when savings are nonpositive "
                  "or index accounting is incomplete. See `out/experiment_results.json` for numbers."]
    else:
        lines += ["", "No real benchmark results exist yet. Configure .env and run the full pipeline."]
    text = "\n".join(lines) + "\n"
    (config.OUT / "experiments.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", help="optional comma-separated evaluation ids")
    args = parser.parse_args()
    results = offline(args.ids.split(",") if args.ids else None)
    analysis = benchmark_analysis()
    (config.OUT / "experiment_results.json").write_text(
        json.dumps({"offline": results, "benchmark": analysis}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(write_report(results, analysis))


if __name__ == "__main__":
    main()
