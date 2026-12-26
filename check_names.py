"""Look for target papers that were found but not counted because of a name format.

Run:  python3 check_names.py
"""
import json
from search import HERE, same_author, same_title
import evaluate as e

requests = {**e.QUERIES, **e.NEW_QUERIES, **getattr(e, "FINAL_QUERIES", {})}
names = {text: query for query, text in requests.items()}
targets = e.TARGETS + e.NEW_TARGETS + getattr(e, "FINAL_TARGETS", [])
count = files = 0
for folder in ("results", "results_expanded"):
    for path in sorted((HERE / folder).glob("*.json")):
        data = json.loads(path.read_text())
        files += 1
        for query, title, author in targets:
            if query != names.get(data["request"]):
                continue
            for p in data["ranked"]:
                if same_title(title, p["title"]) and not same_author(author, p):
                    count += 1
                    old = p.get("ranks_before", p["ranks"] if folder == "results" else {})
                    print(f"{folder} {query}: {p['title'][:60]} ({p['year']})\n"
                          f"   authors: {'; '.join(a for a in p['authors'][:4] if a)}\n"
                          f"   v1 rank: {old.get('cocitation', '-')}, v2 rank: "
                          f"{p['ranks'].get('internal', '-')}, found by {p['found_by']}")
print(f"\nChecked {files} files. {count} possible matches were not counted.")
