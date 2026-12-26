"""Find out why the agent missed papers. Changes nothing and does not use the LLM.

Run:  python3 why_missed.py

For each missed paper it checks three things:
  found, then cut   the searches returned it, but it was outside the best 60
  via references    papers the agent trusts cite it (rank among all papers they cite)
  neither           only new search terms could reach it
"""
import json
from collections import Counter

from search import (FIELDS, HERE, call_openalex, clean, find_candidates, load_env,
                    plain, same_author, same_title)

MISSED = [
    ("Q09", "The classic economic history book analyzing", "The Economics of World War II", "Harrison"),
    ("Q16", "graph retrieval augmented generation", "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models", "Gutiérrez"),
    ("Q17", "distributed commit log", "Discretized Streams: Fault-Tolerant Streaming Computation at Scale", "Zaharia"),
    ("Q19", "theory and practice of translating poetry", "The Translation Studies Reader", "Venuti"),
    ("Q19", "theory and practice of translating poetry", "On Linguistic Aspects of Translation", "Jakobson"),
    ("Q23", "Arabic lexical borrowing", "A Dictionary of Andalusi Arabic", "Corriente"),
    ("Q24", "infant object permanence", "The Construction of Reality in the Child", "Piaget"),
    ("Q25", "underdiagnosis masking", "Gender Differences in ADHD: A Meta-Analysis and Critical Review", "Gaub"),
    ("Q26", "critique of law and society", "Law and the Behavioral Sciences: Is There Any There There?", "Macaulay"),
    ("Q28", "unauthorized disclosure of protected memory", "The Matter of Heartbleed", "Durumeric"),
    ("Q30", "online trust and safety field", "Introducing the Journal of Online Trust and Safety", "Cryst"),
    ("Q31", "climate science evidence", "Our Globally Changing Climate", "Wuebbles"),
]


def saved_result(start):
    """The newest saved result whose request begins with these words."""
    files = sorted((HERE / "results").glob("*.json"), key=lambda f: -f.stat().st_mtime)
    for file in files:
        data = json.loads(file.read_text())
        if data["request"].lower().startswith(start.lower()):
            return data
    return None


def main():
    load_env()
    cut = refs = neither = checked = 0
    for name, start, title, author in MISSED:
        label = f"{name}  {title[:45]:<46}"
        data = saved_result(start)
        if data is None:
            print(label + "no saved result, skipped")
            continue
        is_it = lambda p: same_title(title, p["title"]) and same_author(author, p)
        try:
            plan = data["plan"]
            everything = find_candidates(
                [plan["topic"], *plan["queries"]], plan["titles"], plan["year_from"],
                plan["year_to"], plan["journal_only"], limit=10 ** 6)
            records = [clean(w) for w in call_openalex(
                {"search.title": plain(title), "per_page": 50, "select": FIELDS})["results"]]
        except RuntimeError as error:
            print(label + f"could not check ({error})")
            continue
        checked += 1
        place = next((n for n, p in enumerate(everything, start=1) if is_it(p)), None)

        ids = {p["id"] for p in records if is_it(p)}
        ranked = data["ranked"]
        trusted = sorted((p for p in ranked if p["relevance"] >= 0.6),
                         key=lambda p: -p["relevance"])[:10]
        known = {p["id"] for p in ranked}
        cited = Counter(r for p in trusted for r in set(p["references"]) if r not in known)
        best = max((cited[i] for i in ids), default=0)
        # Count ties against the paper, so this is never too optimistic.
        ref_rank = sum(count >= best for count in cited.values()) if best else None

        found = f"place {place} of {len(everything)}" if place else f"not in {len(everything)}"
        by_refs = (f"cited by {best} of {len(trusted)}, rank {ref_rank} of {len(cited)}"
                   if best else f"cited by 0 of {len(trusted)}")
        print(label + f"searches: {found:<18} references: {by_refs}")
        cut += bool(place)
        refs += bool(best and not place)
        neither += not place and not best
    print(f"\nChecked {checked}: {cut} found then cut, {refs} reachable only through "
          f"references, {neither} neither.")


if __name__ == "__main__":
    main()
