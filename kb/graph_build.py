"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    known = {p["slug"] for p in pages}
    for page in pages:
        g.add_node(f"page:{page['slug']}", type="Page", label=page["title"],
                   title=page["title"], section=page.get("section", ""))
    for page in pages:
        slug, section = page["slug"], page.get("section", "")
        node, section_node = f"page:{slug}", f"section:{section}"
        g.add_node(section_node, type="Section", label=section)
        attrs = {"layer": "deterministic", "source": slug}
        g.add_edge(node, section_node, relation="IN_SECTION", **attrs)
        if page.get("next") in known:
            g.add_edge(node, f"page:{page['next']}", relation="NEXT", **attrs)
        for link in sorted(set(page.get("links", [])) & known):
            g.add_edge(node, f"page:{link}", relation="LINKS_TO", **attrs)
        for symbol in sorted(set(page.get("symbols", []))):
            sym = f"sym:{symbol}"
            g.add_node(sym, type="Symbol", label=symbol)
            g.add_edge(node, sym, relation="MENTIONS", **attrs)
            if "." in symbol:
                obj = symbol.split(".", 1)[0]
                g.add_node(f"obj:{obj}", type="Object", label=obj)
                if not any(d.get("relation") == "MEMBER_OF" for d in g.get_edge_data(sym, f"obj:{obj}", default={}).values()):
                    g.add_edge(sym, f"obj:{obj}", relation="MEMBER_OF", layer="deterministic", source="api")


# ------------------------------------------------------------------ (b) layer
def extract_triples(page: dict, validation: dict | None = None) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    prompt = f"Title: {page['title']}\nSource slug: {page['slug']}\n\n{page['markdown']}"
    reply = llm.chat(prompt, system=EXTRACT_SYSTEM, tier="strong", max_tokens=2600)
    raw = llm.parse_json(reply)
    retried = not isinstance(raw, list)
    if retried:
        retry = prompt + "\n\nReturn strictly valid JSON array: no trailing commas or prose outside the array."
        reply = llm.chat(retry, system=EXTRACT_SYSTEM, tier="strong", max_tokens=2600)
        raw = llm.parse_json(reply)
    repairs = int(retried)
    if not isinstance(raw, list):
        # Repair only syntax; the usual ontology/evidence validation still applies below.
        repair_system = ("Repair malformed JSON syntax. Return a JSON object with one key, triples, "
                         "whose value is a valid JSON array of the original objects. "
                         "Do not add facts or invent missing text. Omit a trailing incomplete object. "
                         "Remove invalid escapes, fix delimiters and preserve every complete string value.")
        repair_prompt = "Malformed response to repair:\n" + reply
        repaired = llm.parse_json(llm.chat(repair_prompt, system=repair_system, tier="strong", max_tokens=1600,
                                            response_format={"type": "json_object"}))
        raw = repaired.get("triples") if isinstance(repaired, dict) else None
        repairs += 1
    counts = {"total": 0, "accepted": 0, "invalid_ontology": 0, "invalid_evidence": 0,
              "invalid_shape": 0, "normalized_types": 0, "duplicates": 0, "parse_error": 0,
              "parse_retries": repairs}
    if not isinstance(raw, list):
        raw = []
        counts["parse_error"] = 1
    out, seen = [], set()
    for triple in raw:
        counts["total"] += 1
        if not isinstance(triple, dict) or any(not isinstance(triple.get(k), str) or not triple[k].strip()
                                             for k in ("head", "tail", "relation", "evidence")):
            counts["invalid_shape"] += 1
            continue
        if triple["relation"] not in RELATIONS:
            counts["invalid_ontology"] += 1
            continue
        if not evidence_ok(triple["evidence"], page["markdown"]):
            counts["invalid_evidence"] += 1
            continue
        item = {k: triple[k].strip() for k in ("head", "tail", "relation", "evidence")}
        if not canon(item["head"]) or not canon(item["tail"]):
            counts["invalid_shape"] += 1
            continue
        for field in ("head_type", "tail_type"):
            typ = triple.get(field)
            if not isinstance(typ, str) or typ not in ENTITY_TYPES:
                typ = "Feature"
                counts["normalized_types"] += 1
            item[field] = typ
        key = (canon(item["head"]), item["relation"], canon(item["tail"]), item["evidence"])
        if key in seen:
            counts["duplicates"] += 1
            continue
        seen.add(key)
        item["source"] = page["slug"]
        out.append(item)
    counts["accepted"] = len(out)
    if validation is not None:
        validation.update(counts)
    return out


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text(encoding="utf-8"))) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    audit_file = config.OUT / "triple_validation.json"
    audits = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.exists() else {}
    todo = [p for p in pages if p["slug"] not in done or audits.get(p["slug"], {}).get("parse_error")]
    if todo:
        usage_file = config.OUT / "triple_usage.json"
        saved_usage = json.loads(usage_file.read_text(encoding="utf-8")) if usage_file.exists() else {}

        def extract_with_audit(page):
            audit = {}
            triples = extract_triples(page, validation=audit)
            return triples, audit, llm.usage_record()

        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a", encoding="utf-8") as f:
            for page, (triples, audit, record) in zip(todo, llm.imap(extract_with_audit, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
                f.flush()
                audits[page["slug"]] = audit
                saved_usage[page["slug"]] = record
                audit_file.write_text(json.dumps(audits, indent=2), encoding="utf-8")
                usage_file.write_text(json.dumps(saved_usage, indent=1), encoding="utf-8")
                (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)), encoding="utf-8")
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    mentioned = {(u, v) for u, v, d in g.edges(data=True) if d.get("relation") == "MENTIONED_IN"}
    for u, v, data in list(g.edges(data=True)):
        if data.get("layer") != "llm":
            continue
        page = f"page:{data.get('source', '')}"
        if page not in g:
            continue
        for entity in (u, v):
            if (entity, page) not in mentioned:
                g.add_edge(entity, page, relation="MENTIONED_IN", layer="derived", source=data["source"])
                mentioned.add((entity, page))
    concepts = {n: set() for n, d in g.nodes(data=True) if d.get("type") == "Page"}
    for u, v, data in g.edges(data=True):
        if data.get("relation") == "MENTIONS" and u in concepts:
            concepts[u].add(v)
        elif data.get("relation") == "MENTIONED_IN" and v in concepts:
            concepts[v].add(u)
    ordered = sorted(concepts)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            weight = len(concepts[a] & concepts[b])
            if weight >= min_shared:
                for u, v in ((a, b), (b, a)):
                    if not any(d.get("relation") == "RELATED" for d in g.get_edge_data(u, v, default={}).values()):
                        g.add_edge(u, v, relation="RELATED", layer="derived", weight=weight, source="derived")


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    page_sets = defaultdict(set)
    for u, v, data in g.edges(data=True):
        if data.get("relation") == "MENTIONS":
            page_sets[v].add(u)
        elif data.get("relation") == "MENTIONED_IN":
            page_sets[u].add(v)
    groups = defaultdict(list)
    for node, sources in page_sets.items():
        typ = g.nodes[node].get("type")
        if typ in {"Symbol", *ENTITY_TYPES} and len(sources) >= min_pages:
            groups[typ].append(node)
    pairs = 0
    for group in groups.values():
        ordered = sorted(group)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                similarity = len(page_sets[a] & page_sets[b]) / len(page_sets[a] | page_sets[b])
                if similarity >= min_jaccard:
                    pairs += 1
                    for u, v in ((a, b), (b, a)):
                        if not any(d.get("relation") == "SIMILAR_TO" for d in g.get_edge_data(u, v, default={}).values()):
                            g.add_edge(u, v, relation="SIMILAR_TO", layer="similar",
                                       weight=round(similarity, 2), source="similar")
    return pairs


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "pages": len(pages), "llm_index": use_llm,
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "layers": dict(Counter(d.get("layer") for *_, d in g.edges(data=True))),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm:
        stats.update(llm.index_usage(config.OUT / "triple_usage.json", [p["slug"] for p in pages]))
        stats.update({"model_strong": config.MODEL_STRONG, "price": config.PRICE})
        stats["llm_seconds"], stats["cost_usd"] = round(stats["llm_seconds"], 1), round(stats["cost_usd"], 6)
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls and stats.get("usage_missing_pages"):  # compatibility with older caches
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
