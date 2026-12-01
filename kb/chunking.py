"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb.

    Rules:
      * A heading line (`## Foo`) starts a new section. Lines inside ``` code fences are
        never headings (code comments often start with '#').
      * The breadcrumb is the page title followed by the *current* H2/H3/... path, e.g.
        "Combos > Arrangements > Lens". The H1 is the page title, do not repeat it.
      * Skip sections whose body (without the breadcrumb) is empty.
      * If a section is longer than `max_chars`, split it on blank lines into pieces of at
        most ~max_chars, each piece keeping the same breadcrumb.
      * Chunk text = breadcrumb + "\\n\\n" + body. Use _chunk() to build the dict.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    chunks, path, section = [], [], []
    fence = None

    def fence_after(line, active):
        match = _FENCE.match(line)
        if not match:
            return active
        marker = match.group(1)
        if active is None:
            return marker
        if marker[0] == active[0] and len(marker) >= len(active) and not line[match.end():].strip():
            return None
        return active

    def flush():
        breadcrumb = " > ".join([page["title"]] + [text for _, text in path])
        # Blank lines inside code belong to the same indivisible block.
        blocks, block, active = [], [], None
        for line in section:
            active = fence_after(line, active)
            if not line.strip() and active is None:
                if block:
                    blocks.append("\n".join(block).strip())
                    block = []
            else:
                block.append(line)
        if block:
            blocks.append("\n".join(block).strip())
        pieces, current = [], ""
        for block in blocks:
            # A code fence may exceed the budget; preserving valid code takes priority.
            parts = [block]
            if len(block) > max_chars and not any(_FENCE.match(line) for line in block.splitlines()):
                parts = []
                remaining = block
                while len(remaining) > max_chars:
                    cut = remaining.rfind(" ", 0, max_chars + 1)
                    cut = cut if cut > 0 else max_chars
                    parts.append(remaining[:cut])
                    remaining = remaining[cut:].lstrip()
                if remaining:
                    parts.append(remaining)
            for part in parts:
                if current and len(current) + 2 + len(part) > max_chars:
                    pieces.append(current)
                    current = ""
                current = current + "\n\n" + part if current else part
        if current:
            pieces.append(current)
        for piece in pieces:
            chunks.append(_chunk(page, len(chunks), breadcrumb, breadcrumb + "\n\n" + piece))
        section.clear()

    for line in page["markdown"].splitlines():
        heading = _HEADING.match(line) if fence is None else None
        if heading:
            flush()
            level, title = len(heading.group(1)), heading.group(2).strip()
            path[:] = [(n, text) for n, text in path if n < level]
            if level > 1:
                path.append((level, title))
        else:
            section.append(line)
            fence = fence_after(line, fence)
    flush()
    return chunks


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
