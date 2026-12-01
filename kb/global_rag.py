"""Bonus 2 — Global Summaries (Community Search with Louvain) for aggregation queries.

Builds Louvain communities over the semantic+entity subgraph of out/graph.json,
summarises each community with MODEL_FAST, and answers global/aggregation questions
from community summaries (referencing Microsoft GraphRAG Global Search, arXiv:2404.16130).

    python -m kb.global_rag --build
    python -m kb.global_rag "Which of the centrality measures documented by Nexus take link direction into account, and which one ignores it?"
"""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache

import networkx as nx

from . import config, llm
from .flat_rag import generate
from .graph_build import load
from .retriever import BM25, tokenize

SUMMARIES_FILE = config.OUT / "community_summaries.json"
SKIP_FOR_LOUVAIN = {"IN_SECTION", "NEXT", "MEMBER_OF"}

SUMMARY_SYSTEM = """Summarize one semantic community of the Graph Nexus SDK knowledge graph.
Given the community's entities, pages, and facts, write a concise 3-5 sentence summary
preserving exact API names, options, behaviors, defaults, and any exceptions or lists.
Cite source page slugs in square brackets like [slug]."""


def build_communities(force: bool = False) -> list[dict]:
    if SUMMARIES_FILE.exists() and not force:
        return json.loads(SUMMARIES_FILE.read_text())

    g = load()
    ug = nx.Graph()
    for n, d in g.nodes(data=True):
        if d.get("type") not in ("Section", "Object"):
            ug.add_node(n, **d)
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_FOR_LOUVAIN:
            continue
        if u in ug and v in ug and u != v:
            w = float(d.get("weight", 1.0))
            if ug.has_edge(u, v):
                ug[u][v]["weight"] += w
            else:
                ug.add_edge(u, v, weight=w)

    comms = [c for c in nx.community.louvain_communities(ug, weight="weight", seed=42) if len(c) >= 3]
    comms.sort(key=len, reverse=True)

    jobs = []
    for cid, members in enumerate(comms):
        pages = sorted(n[5:] for n in members if n.startswith("page:"))
        ents = sorted(g.nodes[n].get("label", n) for n in members if not n.startswith("page:"))
        facts = []
        for u, v, d in g.edges(data=True):
            if u in members and v in members and d.get("layer") == "llm":
                ul = g.nodes[u].get("label", u)
                vl = g.nodes[v].get("label", v)
                facts.append(f"{ul} -[{d['relation']}]-> {vl} [{d.get('source', '')}] {d.get('evidence', '')}")
        prompt = (
            f"Community {cid} ({len(members)} nodes)\n"
            f"Pages: {', '.join(pages[:15])}\n"
            f"Entities: {', '.join(ents[:25])}\n"
            f"Facts:\n" + "\n".join(facts[:35])
        )
        jobs.append((cid, pages, ents[:20], prompt))

    def _summarize(job):
        cid, pages, ents, prompt = job
        text = llm.chat(prompt, system=SUMMARY_SYSTEM, tier="fast", max_tokens=300)
        return {"id": cid, "pages": pages, "entities": ents, "summary": text.strip()}

    summaries = llm.pmap(_summarize, jobs)
    SUMMARIES_FILE.write_text(json.dumps(summaries, indent=1, ensure_ascii=False))
    return summaries


@lru_cache(maxsize=1)
def _load_summaries() -> list[dict]:
    return build_communities(force=False)


def answer(question: str, top_k: int = 6) -> dict:
    summaries = _load_summaries()
    bm = BM25([tokenize(s["summary"] + " " + " ".join(s["entities"]) + " " + " ".join(s["pages"])) for s in summaries])
    ranked = [summaries[i] for i, _ in bm.top(tokenize(question), top_k)]
    if not ranked:
        ranked = summaries[:top_k]
    context = "\n\n".join(f"[community:{s['id']}] (pages: {', '.join(s['pages'][:6])})\n{s['summary']}" for s in ranked)
    ans = generate(question, context)
    pages = list(dict.fromkeys(p for s in ranked for p in s["pages"]))
    return {"answer": ans, "pages": pages, "communities": [s["id"] for s in ranked],
            "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.build:
        s = build_communities(force=True)
        print(f"Built {len(s)} community summaries -> {SUMMARIES_FILE}")
    else:
        q = " ".join(args.question) or "Which of the centrality measures documented by Nexus take link direction into account, and which one ignores it?"
        out = answer(q)
        print(out["answer"], "\n\ncommunities:", out["communities"])
