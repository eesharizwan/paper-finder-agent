"""Run the test queries and compare the five rankings.

Run:  python3 evaluate.py         the first 15 queries (used to improve the agent)
      python3 evaluate.py --new   the 10 queries that tested the first version
      python3 evaluate.py --final the 6 queries that test the added papers
If it stops partway, run it again. Finished answers are saved and reused.
"""
import csv
import random
import sys

from agent import run, save
from links import FINAL, METHODS
from search import HERE, load_env, same_author, same_title

OLD = "cocitation"  # the ranking used by the first version

QUERIES = {
    "Q01": "The paper introducing a distributed graph processing model where computation is expressed as vertex-centric iterations with message passing",
    "Q02": "column-oriented database nested protocol buffers interactive queries petabytes",
    "Q03": "LSM tree Bloom filter merge policy read write amplification",
    "Q04": "central papers on decoupled cloud storage compute data warehouse not MapReduce",
    "Q05": "Papers that critique the original Snapshot Isolation anomaly or extend it to achieve serializability without full locking",
    "Q06": "The foundational book or text arguing that former colonial powers retain economic and political control over newly independent African states through foreign aid and multinational corporations",
    "Q07": "IMF World Bank structural adjustment economic dependency developing nations",
    "Q08": "recent papers after 2022 on digital colonialism or data extraction in Africa, excluding social media privacy essays",
    "Q09": "The classic economic history book analyzing how the Soviet Union mobilized industrial production and war economy resources against Nazi Germany despite severe territorial losses",
    "Q10": "journal articles after 2015 on colonial troops from South Asia or Africa in WWII, not European strategic bombing",
    "Q11": "Historical papers that challenge or revise the traditional view that the atomic bombings of Hiroshima and Nagasaki were solely responsible for Japan's surrender in 1945",
    "Q12": "Comprehensive review analyzing how commercial drug delivery technologies evolved across generations from controlled-release pills to biologics and nanocarriers, highlighting clinical translation barriers",
    "Q13": "how do people use machine learning to predict if a nanoparticle drug will stay stable in the body",
    "Q14": "The classic paper introducing single-error-correcting and double-error-detecting binary linear codes using parity-check matrices and minimum Hamming distance",
    "Q15": "Comparative studies evaluating the error-detection rates of ISBN-10, Verhoeff dihedral group codes, and Damm quasigroup algorithms against phonetic and twin errors",
}
# The agent never sees this list. It is used only to check the results.
TARGETS = [
    ("Q01", "Pregel: A System for Large-Scale Graph Processing", "Malewicz"),
    ("Q02", "Dremel: Interactive Analysis of Web-Scale Datasets", "Melnik"),
    ("Q03", "Monkey: Optimal Navigable Key-Value Store", "Dayan"),
    ("Q04", "The Snowflake Elastic Data Warehouse", "Dageville"),
    ("Q05", "A Critique of ANSI SQL Isolation Levels", "Berenson"),
    ("Q05", "Serializable Isolation for Snapshot Databases", "Cahill"),
    ("Q06", "Neo-Colonialism, the Last Stage of Imperialism", "Nkrumah"),
    ("Q09", "The Economics of World War II", "Harrison"),
    ("Q11", "Racing the Enemy", "Hasegawa"),
    ("Q12", "The evolution of commercial drug delivery technologies", "Vargason"),
    ("Q14", "Error Detecting and Error Correcting Codes", "Hamming"),
]


# Written after the design was frozen. Q20 has no confirmed target papers.
NEW_QUERIES = {
    "Q16": "graph retrieval augmented generation multi-hop reasoning over knowledge graphs",
    "Q17": "distributed commit log partitioning replication and event streaming architectures",
    "Q18": "subword tokenization algorithms for handling rare words and out-of-vocabulary terms in neural language models",
    "Q19": "theory and practice of translating poetry equivalence sound form and cultural loss",
    "Q20": "classical epic motifs underworld descent and Virgil's Aeneid in Harry Potter",
    "Q21": "agenda setting and punctuated equilibrium in American public policy change",
    "Q22": "globalization cultural hybridity and transnational flows in contemporary pop music",
    "Q23": "Arabic lexical borrowing morphological influence and Mozarabic contact in Spanish",
    "Q24": "infant object permanence violation of expectation and early physical reasoning",
    "Q25": "underdiagnosis masking and late presentation of ADHD in women and girls",
}
NEW_TARGETS = [
    ("Q16", "From Local to Global: A Graph RAG Approach to Query-Focused Summarization", "Edge"),
    ("Q16", "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models", "Gutiérrez"),
    ("Q17", "Kafka: a Distributed Messaging System for Log Processing", "Kreps"),
    ("Q17", "Discretized Streams: Fault-Tolerant Streaming Computation at Scale", "Zaharia"),
    ("Q18", "Neural Machine Translation of Rare Words with Subword Units", "Sennrich"),
    ("Q18", "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates", "Kudo"),
    ("Q19", "The Translation Studies Reader", "Venuti"),
    ("Q19", "On Linguistic Aspects of Translation", "Jakobson"),
    ("Q21", "Agendas, Alternatives, and Public Policies", "Kingdon"),
    ("Q21", "Agendas and Instability in American Politics", "Baumgartner"),
    ("Q22", "Global Pop: World Music, World Markets", "Taylor"),
    ("Q23", "A Dictionary of Andalusi Arabic", "Corriente"),
    ("Q23", "A History of the Spanish Language", "Penny"),
    ("Q24", "The Construction of Reality in the Child", "Piaget"),
    ("Q24", "Object permanence in 3 1/2- and 4 1/2-month-old infants", "Baillargeon"),
    ("Q25", "Gender Differences in ADHD: A Meta-Analysis and Critical Review", "Gaub"),
    ("Q25", "Females with ADHD: An expert consensus statement taking a lifespan approach providing guidance for the identification and treatment of attention-deficit/ hyperactivity disorder in girls and women", "Young"),
]
# Written after the ranking of the second version was chosen. "Abuse Types" (Q30)
# was left out before the run because it is a web page, not a paper.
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


def safe(text):
    """Stop spreadsheet apps from treating a title as a formula."""
    text = str(text or "")
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def main():
    load_env()
    queries, targets, sheet_name = QUERIES, TARGETS, "to_score.csv"
    if "--new" in sys.argv[1:]:
        queries, targets, sheet_name = NEW_QUERIES, NEW_TARGETS, "to_score_new.csv"
    if "--final" in sys.argv[1:]:
        queries, targets, sheet_name = FINAL_QUERIES, FINAL_TARGETS, "to_score_final.csv"
    answers, failed = {}, []
    for number, (name, request) in enumerate(queries.items(), start=1):
        print(f"\n[{number}/{len(queries)}] {name}", file=sys.stderr)
        try:
            plan, ranked, removed = run(request)
        except RuntimeError as error:
            print(f"Failed: {error}", file=sys.stderr)
            failed.append(name)
            continue
        save(request, plan, ranked, removed)
        answers[name] = (plan, ranked, removed)

    print("\nFilters used")
    for name, (plan, ranked, removed) in answers.items():
        print(f"  {name}: from {plan['year_from']}, to {plan['year_to']}, journal only "
              f"{plan['journal_only']}, rejected {plan['rejected']}, excluded {len(removed)}, "
              f"kept {len(ranked)}")

    print("\nPapers added by co-citation: " + ", ".join(
        f"{name} {sum('co-citation' in p['found_by'] for p in ranked)}"
        for name, (_, ranked, _) in answers.items()))
    print("\nRank of each target paper (- means it was not in the results)")
    print("'v1' is the first version. 'v2' is the second version, which adds papers.")
    print("'v1+int' uses v2's ranking without the added papers.\n")
    before = {OLD: [], FINAL: []}
    print(f"{'':4} {'Target':<42}" + f"{'v1':>5}{'v2':>5}{'v1+int':>8} |"
          + "".join(f"{m:>11}" for m in METHODS) + "  found by")
    ranks = {m: [] for m in METHODS}
    for name, title, author in targets:
        if name not in answers:
            continue
        _, ranked, removed = answers[name]
        hits = [p for p in ranked if same_title(title, p["title"]) and same_author(author, p)]
        row = {m: min((p["ranks"][m] for p in hits), default=None) for m in METHODS}
        for m in METHODS:
            ranks[m].append(row[m])
        old = {m: min((p["ranks_before"][m] for p in hits if "ranks_before" in p),
                      default=None) for m in before}
        for m in before:
            before[m].append(old[m])
        if hits:
            note = " + ".join(dict.fromkeys(w for p in hits for w in p["found_by"]))
        else:
            note = ("removed by exclusions"
                    if any(same_title(title, p["title"]) for p in removed) else "not found")
        print(f"{name:4} {title[:40]:<42}{old[OLD] or '-':>5}{row[FINAL] or '-':>5}{old[FINAL] or '-':>8} |"
              + "".join(f"{row[m] or '-':>11}" for m in METHODS) + f"  {note}")
    total = len(ranks["relevance"])
    if total:
        def top10(values):
            return sum(bool(r) and r <= 10 for r in values)

        def mean(values):
            return sum(1 / r for r in values if r) / total

        found = "Found at any rank (of " + str(total) + ")"
        print(f"\n{'':4} {found:<42}{sum(map(bool, before[OLD])):>5}"
              f"{sum(map(bool, ranks[FINAL])):>5}{sum(map(bool, before[FINAL])):>8} |")
        print(f"{'':4} {'In the top 10 (of ' + str(total) + ')':<42}"
              + f"{top10(before[OLD]):>5}{top10(ranks[FINAL]):>5}{top10(before[FINAL]):>8} |"
              + "".join(f"{sum(bool(r) and r <= 10 for r in ranks[m]):>11}" for m in METHODS))
        print(f"{'':4} {'Average of 1/rank (higher is better)':<42}"
              + f"{mean(before[OLD]):>5.2f}{mean(ranks[FINAL]):>5.2f}{mean(before[FINAL]):>8.2f} |"
              + "".join(f"{sum(1 / r for r in ranks[m] if r) / total:>11.2f}" for m in METHODS))

    # A blind scoring sheet: every paper in either version's top 10, shuffled, no ranks shown.
    sheet = HERE / sheet_name
    count = 0
    started = False
    if sheet.exists():
        with sheet.open(newline="", encoding="utf-8-sig") as file:
            started = any((row.get("score (0, 1 or 2)") or "").strip()
                          for row in csv.DictReader(file))
    if started:
        print(f"\nKept your existing {sheet.name}, so no scores are lost.")
    elif not failed:
        with sheet.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(["query", "request", "paper_id", "title", "year", "venue",
                             "type", "abstract", "score (0, 1 or 2)"])
            for name, (_, ranked, _) in answers.items():
                pool = [p for p in ranked if p["ranks"][FINAL] <= 10
                        or p.get("ranks_before", {}).get(OLD, 99) <= 10]
                random.Random(name).shuffle(pool)
                for p in pool:
                    writer.writerow([name, queries[name], p["id"], safe(p["title"]), p["year"],
                                     safe(p["venue"]), p["type"], safe(p["abstract"][:600]), ""])
                    count += 1
        print(f"\nSaved {count} papers to {sheet.name}")
    if failed:
        print(f"\nThese failed: {', '.join(failed)}. Run this again to retry them.")


if __name__ == "__main__":
    main()
