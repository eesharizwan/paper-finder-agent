"""Check whether the papers the agent missed are in OpenAlex at all.

Run:  python3 missed.py
"""
from search import FIELDS, call_openalex, clean, load_env, plain, same_author, same_title

MISSED = [
    ("Q09", "The Economics of World War II", "Harrison"),
    ("Q16", "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models", "Gutiérrez"),
    ("Q17", "Kafka: a Distributed Messaging System for Log Processing", "Kreps"),
    ("Q17", "Discretized Streams: Fault-Tolerant Streaming Computation at Scale", "Zaharia"),
    ("Q19", "The Translation Studies Reader", "Venuti"),
    ("Q19", "On Linguistic Aspects of Translation", "Jakobson"),
    ("Q23", "A Dictionary of Andalusi Arabic", "Corriente"),
    ("Q24", "The Construction of Reality in the Child", "Piaget"),
    ("Q25", "Gender Differences in ADHD: A Meta-Analysis and Critical Review", "Gaub"),
    ("Q26", "Law and the Behavioral Sciences: Is There Any There There?", "Macaulay"),
    ("Q27", "Settlers of Color and \"Immigrant\" Hegemony: \"Locals\" in Hawai'i", "Trask"),
    ("Q28", "The Matter of Heartbleed", "Durumeric"),
    ("Q29", "Revisiting the Scaling Properties of Downstream Metrics in Large Language Model Training", "Krajewski"),
    ("Q30", "Introducing the Journal of Online Trust and Safety", "Cryst"),
    ("Q31", "Ten Facts about the Economics of Climate Change and Climate Policy", "Nunn"),
    ("Q31", "Our Globally Changing Climate", "Wuebbles"),
]

load_env()
present = failed = 0
for query, title, author in MISSED:
    try:
        found = [clean(w) for w in call_openalex(
            {"search.title": plain(title), "per_page": 50, "select": FIELDS})["results"]]
    except RuntimeError as error:
        print(f"{query}  COULD NOT CHECK  {title[:60]}  ({error})")
        failed += 1
        continue
    hits = [p for p in found if same_title(title, p["title"]) and same_author(author, p)]
    if hits:
        present += 1
        best = max(hits, key=lambda p: p["citations"])
        print(f"{query}  IN OPENALEX  {title[:60]}  ({best['year']}, {best['citations']} "
              f"citations, abstract: {'yes' if best['abstract'] else 'no'})")
    else:
        near = f"closest: {found[0]['title'][:60]}" if found else "nothing similar"
        print(f"{query}  NOT FOUND    {title[:60]}  ({near})")
print(f"\n{present} of {len(MISSED)} missed papers are in OpenAlex."
      + (f" {failed} could not be checked." if failed else ""))
