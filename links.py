"""ISSR: rerank papers by how they are linked to the most relevant ones.

agent.py uses this file. It compares five rankings of the same papers:
  relevance    the LLM relevance score only
  citations    relevance + how often each paper is cited overall
  internal     relevance + how many of the found papers cite it
  issr         relevance + co-citation and coupling with the top papers
  cocitation   relevance + co-citation with the top papers, without coupling
"""
import collections
import hashlib
import json
import math
import os
import statistics
import sys
import time

import requests

from search import CACHE, call_openalex

METHODS = ("relevance", "citations", "internal", "issr", "cocitation")
FINAL = "internal"   # the ranking the agent shows, chosen using the first 25 queries
WEIGHT = 0.3        # share of the final score that comes from citation signals
SEEDS = 10          # how many top papers act as the trusted group
SEED_MINIMUM = 0.6  # lowest relevance score a trusted paper can have
SAMPLE = 100        # how many citing papers to check for each trusted paper
EXPAND = 15         # how many missing papers co-citation may add
MIN_TOGETHER = 3    # a missing paper must be cited with trusted papers this often
S2_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"


def citing_papers(paper):
    """Reference lists of up to 100 randomly chosen papers that cite this one."""
    if not paper["citations"]:
        return []
    try:
        data = call_openalex({"filter": "cites:" + "|".join(paper["ids"]),
                              "sample": SAMPLE, "seed": 42, "per_page": 100,
                              "select": "id,referenced_works"})
    except RuntimeError as error:
        print(f"Warning: no citing papers for '{paper['title'][:50]}'. {error}",
              file=sys.stderr)
        return []
    return [{r.rsplit("/", 1)[-1] for r in work.get("referenced_works") or []}
            for work in data["results"]]


def s2_references(papers):
    """Reference lists from Semantic Scholar, a second source for the gaps."""
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    doi = {p["id"]: p["doi"].split("doi.org/")[-1] for p in papers if p.get("doi")}
    if not key or not doi:
        return {}
    names = list(doi)
    ids = [f"DOI:{doi[n]}" for n in names]
    saved = CACHE / f"s2-{hashlib.sha256(json.dumps(ids).encode()).hexdigest()}.json"
    if saved.exists():
        found = json.loads(saved.read_text())
    else:
        found, problem = None, ""
        for attempt in range(5):
            time.sleep(1.1 if attempt == 0 else 2 ** attempt)
            try:
                reply = requests.post(S2_URL, params={"fields": "references.title"},
                                      headers={"x-api-key": key}, json={"ids": ids},
                                      timeout=60)
            except requests.RequestException as error:
                problem = type(error).__name__
                continue
            if reply.ok:
                found = reply.json()
                CACHE.mkdir(exist_ok=True)
                saved.write_text(json.dumps(found))
                break
            problem = f"error {reply.status_code}: {reply.text[:200]}"
            if reply.status_code != 429 and reply.status_code < 500:
                break
        if found is None:
            print(f"Warning: Semantic Scholar did not answer. {problem}", file=sys.stderr)
            return {}
    return {name: {r["paperId"] for r in (item or {}).get("references") or []
                   if r.get("paperId")}
            for name, item in zip(names, found)}


def overlap(a, b):
    """Shared references, adjusted for list length. None if a list is missing."""
    return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else None


def average(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def scale(values):
    """Stretch so the largest is 1. Unknown values stay unknown (None)."""
    top = max((v for v in values if v is not None), default=0)
    return [None if v is None else (v / top if top else 0.0) for v in values]


def fill(values):
    """Give unknown values the middle known value, so that missing data is
    neither rewarded nor punished."""
    known = [v for v in values if v is not None]
    if not known:
        return None
    middle = statistics.median(known)
    return [middle if v is None else v for v in values]


def trusted(papers):
    """The most relevant papers. papers must be sorted by relevance."""
    return [p for p in papers if p["relevance"] >= SEED_MINIMUM
            and (p["references"] or p["citations"])][:SEEDS]


def missing_papers(papers, known):
    """Ids of papers often cited together with trusted ones but not found yet.

    Uses the same co-citation score as the ranking. A paper must appear with at
    least two trusted papers, so that one unusual paper cannot decide.
    """
    seeds = trusted(papers)
    if len(seeds) < 3:
        return []
    score, times, partners = (collections.Counter() for _ in range(3))
    for seed in seeds:
        lists = citing_papers(seed)
        counts = collections.Counter(r for refs in lists for r in refs if r not in known)
        for paper, n in counts.items():
            score[paper] += n / (len(lists) + 5)
            times[paper] += n
            partners[paper] += 1
    good = [p for p in score if times[p] >= MIN_TOGETHER and partners[p] >= 2]
    return sorted(good, key=lambda p: (-score[p], p))[:EXPAND]


def link_scores(papers):
    """Score each paper's links to the trusted group. 

    Returns (ISSR scores, co-citation-only scores, trusted papers).
    """
    seeds = trusted(papers)
    if len(seeds) < 3:
        return None, None, seeds
    citers = {s["id"]: citing_papers(s) for s in seeds}
    second = s2_references(papers)
    cocited, coupled = [], []
    for p in papers:
        others = [s for s in seeds if s["id"] != p["id"]]
        # Co-citation: of the papers citing a trusted paper, how many also cite p?
        # Papers with under 5 citations are too new to judge, so leave them unknown.
        shares = [sum(bool(refs & set(p["ids"])) for refs in citers[s["id"]])
                  / (len(citers[s["id"]]) + 5)
                  for s in others if citers[s["id"]]]
        cocited.append(average(shares) if p["citations"] >= 5 else None)
        # Coupling: how many references does p share with a trusted paper?
        pairs = []
        for s in others:
            both = [overlap(set(p["references"]), set(s["references"])),
                    overlap(second.get(p["id"]), second.get(s["id"]))]
            pairs.append(max((v for v in both if v is not None), default=None))
        coupled.append(average(pairs))
    for p, a, b in zip(papers, cocited, coupled):
        p["cocitation"], p["coupling"] = a, b
    only_cocited = fill(scale(cocited))
    signals = [v for v in (only_cocited, fill(scale(coupled))) if v]
    if not signals:
        return None, None, seeds
    return [average(values) for values in zip(*signals)], only_cocited, seeds


def rank_all(papers):
    """Give every paper a score and a rank under each method.

    papers must already be sorted by relevance. Ties keep that order.
    """
    signals = {"relevance": None}
    signals["citations"] = scale([math.log1p(p["citations"]) for p in papers])
    signals["internal"] = scale([math.log1p(sum(
        bool(set(q["references"]) & set(p["ids"])) for q in papers if q is not p))
        for p in papers])
    signals["issr"], signals["cocitation"], seeds = link_scores(papers)
    for p in papers:
        p["final"], p["ranks"] = {}, {}
    for method in METHODS:
        signal = signals[method]
        for n, p in enumerate(papers):
            p["final"][method] = round(p["relevance"] if signal is None else
                                       (1 - WEIGHT) * p["relevance"] + WEIGHT * signal[n], 4)
        for rank, p in enumerate(sorted(papers, key=lambda p: -p["final"][method]), start=1):
            p["ranks"][method] = rank
    if signals["issr"] is None:
        print("Warning: too little citation data, so ISSR equals relevance here.",
              file=sys.stderr)
    return [s["title"] for s in seeds]
