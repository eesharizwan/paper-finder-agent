"""Fair test of searching again, on topics chosen before the agent ran on them.

Run:  python3 evaluate_fresh.py

Rule set before the run: keep the extra rounds only if they retrieve more of these
target papers and place at least as many of them in the top 10.
If it stops partway, run it again. Finished answers are saved and reused.

Left out before the run because they are not papers: a 1954 newsreel and a 1954
New York Times article (Q35).
"""
import sys

import evaluate_loop
from search import (FIELDS, call_openalex, clean, load_env, plain, same_author,
                    same_title)

QUERIES = {
    "Q32": "Immanuel Kant moral philosophy autonomy practical reason and the categorical imperative",
    "Q33": "Lagrangian and Hamiltonian formulations variational principles and conservation laws in classical mechanics",
    "Q34": "delegation bureaucratic discretion expertise and subversion in principal agent spatial models",
    "Q35": "early machine translation history Georgetown IBM 1954 demonstration and decade of optimism",
    "Q36": "teaching literature reader authority interpretive conventions and critical resistance in literary pedagogy",
    "Q37": "computational modeling of language experience privacy norms and social learning in complex tasks",
}
TARGETS = [
    ("Q32", "Immanuel Kant", "Rohlf"),
    ("Q32", "Kant's Moral Philosophy", "Johnson"),
    ("Q33", "Mechanics", "Landau"),
    ("Q33", "Theoretical Mechanics of Particles and Continua", "Fetter"),
    ("Q34", "Expertise, Subversion, and Bureaucratic Discretion", "Gailmard"),
    ("Q34", "Spatial Models of Delegation", "Bendor"),
    ("Q35", "The Georgetown-IBM Experiment Demonstrated in January 1954", "Hutchins"),
    ("Q36", "Authorizing Readers: Resistance and Respect in the Teaching of Literature", "Rabinowitz"),
    ("Q36", "The Crafty Reader", "Scholes"),
    ("Q37", "Can LLMs Keep a Secret? Testing Privacy Implications of Language Models via Contextual Integrity Theory", "Mireshghallah"),
    ("Q37", "Language and Experience: A Computational Model of Social Learning in Complex Tasks", "Colas"),
]


def main():
    load_env()
    evaluate_loop.GROUPS = (("Fresh 6", QUERIES, TARGETS),)
    sys.argv = [sys.argv[0], *QUERIES]
    evaluate_loop.main()
    # Checked after the run and shown for information only. It does not change the rule.
    print("\nIs each target in OpenAlex?")
    for name, title, author in TARGETS:
        try:
            found = [clean(w) for w in call_openalex(
                {"search.title": plain(title), "per_page": 50, "select": FIELDS})["results"]]
            answer = any(p["title"] and same_title(title, p["title"]) and same_author(author, p)
                         for p in found)
            print(f"  {name}  {title[:50]:<52} {'yes' if answer else 'not found'}")
        except RuntimeError as error:
            print(f"  {name}  {title[:50]:<52} could not check ({error})")


if __name__ == "__main__":
    main()
