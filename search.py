"""Get candidate papers from OpenAlex. agent.py uses this file.

You can still run it alone:  python3 search.py "your request here"
"""
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
URL = "https://api.openalex.org/works"
FIELDS = ("id,doi,title,publication_year,type,authorships,primary_location,"
          "cited_by_count,referenced_works,abstract_inverted_index")


def load_env():
    """Read KEY=value lines from the .env file next to this script."""
    path = HERE / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                name, value = line.split("=", 1)
                os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def call_openalex(params):
    """Send one request. Reuse saved answers, and wait and retry if busy."""
    name = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    saved = CACHE / f"{name}.json"
    if saved.exists():
        return json.loads(saved.read_text())

    key = os.environ.get("OPENALEX_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    problem = ""
    for attempt in range(5):
        if "search.semantic" in params:
            time.sleep(1.1)  # OpenAlex allows 1 meaning search per second
        try:
            reply = requests.get(URL, params=params, headers=headers, timeout=30)
        except requests.RequestException as error:
            problem = f"connection problem ({type(error).__name__})"
        else:
            if reply.ok:
                CACHE.mkdir(exist_ok=True)
                saved.write_text(json.dumps(reply.json()))
                return reply.json()
            problem = f"error {reply.status_code}: {reply.text[:200]}"
            if reply.status_code != 429 and reply.status_code < 500:
                break  # retrying will not fix a bad request or a bad key
        if attempt < 4:
            time.sleep(2 ** attempt)  # 1, 2, 4, 8 seconds
    raise RuntimeError(f"OpenAlex {problem}")


def read_abstract(index):
    """OpenAlex stores abstracts as word -> positions. Rebuild the text."""
    words = [(place, word) for word, places in (index or {}).items() for place in places]
    return " ".join(word for _, word in sorted(words))


def clean(work):
    source = (work.get("primary_location") or {}).get("source") or {}
    return {
        "id": work["id"].rsplit("/", 1)[-1],
        "title": work.get("title") or "(no title)",
        "year": work.get("publication_year"),
        "type": work.get("type"),
        "authors": [a["author"].get("display_name") for a in work.get("authorships") or []],
        "venue": source.get("display_name"),
        "venue_type": source.get("type"),
        "citations": work.get("cited_by_count") or 0,
        "doi": work.get("doi"),
        "abstract": read_abstract(work.get("abstract_inverted_index")),
        "references": [r.rsplit("/", 1)[-1] for r in work.get("referenced_works") or []],
    }


def plain(title):
    return " ".join(re.findall(r"\w+", (title or "").lower()))


def same_title(guess, title):
    """True if the titles match, allowing a missing subtitle or a small typo."""
    a, b = plain(guess), plain(title)
    main_part = plain((title or "").split(":")[0])
    return bool(a) and (a == b or a == main_part or SequenceMatcher(None, a, b).ratio() >= 0.9)


def surnames(names):
    """Last names in lower case, without accents."""
    simple = ("".join(c for c in unicodedata.normalize("NFKD", name or "")
                      if not unicodedata.combining(c)) for name in names)
    # Names can be written "Jakub Krajewski" or "Krajewski, Jakub".
    last = (plain(name.split(",")[0]) for name in simple)
    return {name.split()[-1] for name in last if name}


def same_author(author, paper):
    """True if the author matches, or if one side does not name any author."""
    wanted, listed = surnames([author or ""]), surnames(n or "" for n in paper["authors"])
    return not wanted or not listed or bool(wanted & listed)


def allowed(paper, year_from, year_to, journal_only):
    """Check the hard limits on the paper itself, not only in the search."""
    year = paper["year"]
    if year_from and (not year or year < year_from):
        return False
    if year_to and (not year or year > year_to):
        return False
    if journal_only and not (paper["type"] in ("article", "review")
                             and paper["venue_type"] == "journal"):
        return False
    return True


def find_candidates(queries, titles=(), year_from=None, year_to=None,
                    journal_only=False, limit=60):
    """Search each query by keywords and by meaning, look up any suggested
    titles, and merge everything into one list.

    Papers near the top of a list score higher, and papers found by several
    searches add their scores together (reciprocal rank fusion).
    """
    if isinstance(queries, str):
        queries = [queries]
    limits = []
    if year_from:
        limits.append(f"publication_year:>{year_from - 1}")
    if year_to:
        limits.append(f"publication_year:<{year_to + 1}")
    searches = [(how, text, label) for text in queries for how, label in
                (("search", "keywords"), ("search.semantic", "meaning"))]
    titles = [t if isinstance(t, dict) else {"title": t, "author": ""} for t in titles]
    writer = {t["title"]: t["author"] for t in titles}
    searches += [("search.title", t["title"], "title") for t in titles]

    papers, scores, errors = {}, {}, []
    for how, text, label in searches:
        params = {how: text[:1400], "per_page": 50, "select": FIELDS}
        if limits:
            params["filter"] = ",".join(limits)
        try:
            found = [clean(work) for work in call_openalex(params)["results"]]
        except RuntimeError as error:
            errors.append(f"{label} search: {error}")
            continue
        if label == "title":  # keep only the real match, not similar titles
            matches = [p for p in found if same_title(text, p["title"])
                       and same_author(writer[text], p)]
            found = sorted(matches, key=lambda p: -p["citations"])[:1]
        for rank, item in enumerate(found, start=1):
            if not allowed(item, year_from, year_to, journal_only):
                continue
            paper = papers.setdefault(item["id"], {**item, "found_by": []})
            if label not in paper["found_by"]:
                paper["found_by"].append(label)
            scores[item["id"]] = scores.get(item["id"], 0) + 1 / (60 + rank)
    if len(errors) == len(searches):
        raise RuntimeError("Every search failed.\n" + "\n".join(errors))
    for error in errors:
        print(f"Warning: one search failed. {error}", file=sys.stderr)
    # Confirmed titles always make the list. The rest are ordered by score.
    best = sorted(papers, key=lambda i: ("title" in papers[i]["found_by"], scores[i]),
                  reverse=True)[:limit]
    best.sort(key=lambda i: scores[i], reverse=True)
    return [papers[i] for i in best]


def fetch_papers(ids):
    """Get up to 50 papers by their OpenAlex ids."""
    if not ids:
        return []
    data = call_openalex({"filter": "openalex:" + "|".join(ids[:50]),
                          "per_page": 50, "select": FIELDS})
    return [clean(work) for work in data["results"]]


def show(papers, count=20):
    print(f"\nFound {len(papers)} candidates. Top {min(count, len(papers))}:\n")
    for rank, p in enumerate(papers[:count], start=1):
        print(f"{rank:2}. {p['title']} ({p['year']})")
        print(f"    {p['citations']} citations | {len(p['references'])} references"
              f" | found by {' + '.join(p['found_by'])}")


if __name__ == "__main__":
    load_env()
    if len(sys.argv) < 2:
        sys.exit('Usage: python3 search.py "your request here"')
    try:
        show(find_candidates(" ".join(sys.argv[1:])))
    except RuntimeError as error:
        sys.exit(str(error))
