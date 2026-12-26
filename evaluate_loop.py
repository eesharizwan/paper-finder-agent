"""Test whether searching again helps. Each query runs once, and the ranking after
the first round is compared with the ranking after the extra rounds.

Run:  python3 evaluate_loop.py           all queries used so far
      python3 evaluate_loop.py Q16 Q17   only these queries
If it stops partway, run it again. Finished answers are saved and reused.
Every one of these queries was seen before the extra rounds were added, so only new
topics can show whether the gain is general.
"""
import csv
import sys

from agent import EXTRA_ROUNDS, run
from evaluate import NEW_QUERIES, NEW_TARGETS, QUERIES, TARGETS
from links import FINAL
from search import HERE, load_env, same_author, same_title

FINAL_QUERIES = {
    "Q26": "critique of law and society scholarship gap between intellectual ambitions and empirical research practice",
    "Q27": "colonialism and incorporation distinguishing immigrant minorities from colonized and indigenous populations",
    "Q28": "unauthorized disclosure of protected memory across security boundaries systemic vulnerability measurement and mitigation",
    "Q29": "scaling laws for predicting downstream language model performance under fixed data and compute budgets",
    "Q30": "online trust and safety field organization platform abuse taxonomy and policy frameworks",
    "Q31": "climate science evidence economic impacts and climate policy design intersection",
}
FINAL_TARGETS = [
    ("Q26", "Law and the Behavioral Sciences: Is There Any There There?", "Macaulay"),
    ("Q26", "Law and Society: Project and Practice", "Abel"),
    ("Q27", "Colonized and Immigrant Minorities", "Blauner"),
    ("Q27", "Settlers of Color and \"Immigrant\" Hegemony: \"Locals\" in Hawai'i", "Trask"),
    ("Q28", "The Matter of Heartbleed", "Durumeric"),
    ("Q28", "Meltdown: Reading Kernel Memory from User Space", "Lipp"),
    ("Q29", "Revisiting the Scaling Properties of Downstream Metrics in Large Language Model Training", "Krajewski"),
    ("Q29", "Pre-training under infinite compute", "Kim"),
    ("Q30", "Introducing the Journal of Online Trust and Safety", "Cryst"),
    ("Q31", "Ten Facts about the Economics of Climate Change and Climate Policy", "Nunn"),
    ("Q31", "Our Globally Changing Climate", "Wuebbles"),
]

GROUPS = (("First 15", QUERIES, TARGETS), ("New 10", NEW_QUERIES, NEW_TARGETS),
          ("Further 6", FINAL_QUERIES, FINAL_TARGETS))


def find(papers, title, author):
    hits = [p for p in papers if same_title(title, p["title"]) and same_author(author, p)]
    return min(hits, key=lambda p: p["ranks"][FINAL], default=None)


def show(name, rows):
    n = len(rows)
    print(f"{name:<10} {'Retrieved':>10} {'Without titles':>15} {'Top 10':>8} {'Mean 1/rank':>12}   (of {n})")
    for label, key in (("one round", "first"), ("with loop", "loop")):
        ranks = [r[key]["ranks"][FINAL] for r in rows if r[key]]
        free = sum(any(f != "title" for f in r[key]["found_by"]) for r in rows if r[key])
        print(f"  {label:<8} {len(ranks):>10} {free:>15} {sum(r <= 10 for r in ranks):>8} "
              f"{sum(1 / r for r in ranks) / n:>12.2f}")


def main():
    load_env()
    only = set(sys.argv[1:])
    everything, failed = [], []
    for group, queries, targets in GROUPS:
        rows = []
        for name, request in queries.items():
            if only and name not in only:
                continue
            print(f"\n[{name}]", file=sys.stderr)
            try:
                plan, ranked, _, first = run(request, rounds=EXTRA_ROUNDS, compare=True)
            except RuntimeError as error:
                print(f"Failed: {error}", file=sys.stderr)
                failed.append(name)
                continue
            print(f"{name}  " + " | ".join(plan.get("decisions", ["no decision"])))
            for q, title, author in targets:
                if q == name:
                    row = {"query": q, "title": title, "first": find(first, title, author),
                           "loop": find(ranked, title, author)}
                    rows.append(row)
                    rank = lambda p: p["ranks"][FINAL] if p else "-"
                    by = " + ".join(row["loop"]["found_by"]) if row["loop"] else "not found"
                    print(f"      {title[:50]:<52} {rank(row['first']):>3} -> "
                          f"{rank(row['loop']):>3}  {by}")
        if rows:
            show(group, rows)
        everything += rows
    if everything:
        print()
        show("All", everything)
        if not only:
            with (HERE / "loop_results.csv").open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(["query", "target", "rank after one round", "rank with loop", "found by"])
                for r in everything:
                    writer.writerow([r["query"], r["title"],
                                     *(r[k]["ranks"][FINAL] if r[k] else "" for k in ("first", "loop")),
                                     " + ".join(r["loop"]["found_by"]) if r["loop"] else ""])
            print("\nSaved loop_results.csv")
    if failed:
        print(f"\nThese failed: {', '.join(failed)}. Run this again to retry them.")


if __name__ == "__main__":
    main()
