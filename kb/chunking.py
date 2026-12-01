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
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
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
    # Part 2 — walk the lines, track the heading path, flush a chunk per section
    chunks: list[dict] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def _breadcrumb() -> str:
        return " > ".join([page["title"]] + [t for _, t in path])

    def _flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        bc = _breadcrumb()
        limit = max(200, max_chars - len(bc) - 2)
        if len(body) <= limit:
            chunks.append(_chunk(page, len(chunks), bc, f"{bc}\n\n{body}"))
            return
        # Split long sections on blank lines while preserving breadcrumb
        paras = re.split(r"\n\s*\n", body)
        cur = ""
        for p in paras:
            p = p.strip()
            if not p:
                continue
            cand = f"{cur}\n\n{p}" if cur else p
            if len(cand) <= limit:
                cur = cand
            else:
                if cur:
                    chunks.append(_chunk(page, len(chunks), bc, f"{bc}\n\n{cur}"))
                cur = p
        if cur:
            chunks.append(_chunk(page, len(chunks), bc, f"{bc}\n\n{cur}"))

    for line in page["markdown"].splitlines():
        if _FENCE.match(line.lstrip()):
            in_fence = not in_fence
            buf.append(line)
            continue
        if not in_fence:
            m = _HEADING.match(line)
            if m:
                _flush()
                lvl, title = len(m.group(1)), m.group(2).strip()
                if lvl == 1:
                    path = []
                else:
                    path = [(l, t) for l, t in path if l < lvl] + [(lvl, title)]
                continue
        buf.append(line)
    _flush()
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
