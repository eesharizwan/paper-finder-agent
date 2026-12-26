# Paper finder agent

Describe the research papers you want in plain language, and the agent returns a ranked list with a reason for each one. It ranks papers by how well they match the request and by **co-citation**: how often later papers cite them together with the most relevant results.

## What you need for setup

- Python 3.10 or later
- A free [OpenAlex API key](https://openalex.org/settings/api)
- A key for an OpenAI-compatible LLM service. The agent uses the University of Illinois [Lumen](https://lumen.ncsa.illinois.edu/) service. It was developed with GLM-5.3, which Lumen has since replaced, so the default is now GLM-5.4. Lumen asks you to accept a notice before you first use that model.
- Optional: a [Semantic Scholar API key](https://www.semanticscholar.org/product/api), used only for the coupling comparison in `evaluate.py`

## Set it up

```bash
git clone https://github.com/eesharizwan/paper-finder-agent.git
cd paper-finder-agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and add your keys. Git ignores this file, so your keys stay on your computer.

To use a different LLM service, change `LUMEN_BASE_URL` and `LUMEN_MODEL`. It must support the `/chat/completions` format.

## Run it

**Web page:**

```bash
python3 web.py
```

Then open http://localhost:8000. A new request usually takes one to two minutes, depending on the LLM service. Use the switch above the results to compare the ranking with and without citation links.

**Terminal:**

```bash
python3 agent.py "LSM tree Bloom filter merge policy read write amplification" --find "Monkey"
```

Add `--again` to let the agent follow references and search again. On the web page, tick the box below the request.

`--find` is optional. It shows where one paper ranks under each method.

## How it works

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) graph with these steps:

1. **Plan.** The LLM extracts a topic, keyword queries, relevance criteria, exclusions, and likely titles.
2. **Check.** A date or journal filter is used only if the request contains the words for it.
3. **Search.** OpenAlex is searched by keywords and by meaning, and suggested titles are confirmed by title and author.
4. **Score.** The LLM rates each paper against the criteria and the whole request.
5. **Look again (optional).** The agent collects papers that its best results cite and scores them. The LLM then decides whether to search again with new terms or finish.
6. **Rerank.** The final score is 70% relevance and 30% co-citation with up to 10 of the most relevant papers.

| File | What it does |
|---|---|
| `agent.py` | Plans the search, checks filters, and scores papers |
| `search.py` | Searches OpenAlex and merges the results |
| `links.py` | Calculates co-citation and the comparison rankings |
| `web.py`, `page.html` | The web page |
| `evaluate.py` | Runs the test queries with one search round |
| `evaluate_loop.py` | Tests whether searching again helps |
| `evaluate_fresh.py` | Tests searching again on topics chosen before the run |
| `why_missed.py` | Checks why papers were missed |
| `baseline_scores.csv` | Find Papers and Google Scholar scores for each query |
| `baseline_targets.csv` | Where each target paper ranked in Find Papers and Google Scholar |

## Results

Number of target papers in the top 10, with one search round:

| Ranking | First 15 queries (11 targets) | New queries (17 targets) |
|---|---|---|
| Relevance only | 9 | 5 |
| Relevance + total citations | 10 | 8 |
| Relevance + citations within the results | 10 | 8 |
| Relevance + co-citation + coupling | 10 | 7 |
| **Relevance + co-citation (final)** | **10** | **8** |

The first 15 queries were used to improve the agent. The new queries were run after the design was fixed. Co-citation improved on relevance alone but did not beat total citation counts.

These results used GLM-5.3. A new run uses GLM-5.4, so its results may differ.

A second version, which also uses co-citation to find papers the search missed, is on the `citation-expansion` branch. It found more targets on the first 25 queries (22 of 28 instead of 19) but no more on six further topics (5 of 11 for both versions), so it was not adopted.

**Searching again** found more targets but did not rank them better, so it is off by default. All runs used GLM-5.4:

| | Retrieved | In the top 10 | Mean 1/rank |
|---|---|---|---|
| 31 earlier queries (39 targets), one round | 23 | 19 | 0.39 |
| 31 earlier queries, searching again | 26 | 21 | 0.37 |
| 6 fresh topics (11 targets), one round | 4 | 2 | 0.12 |
| 6 fresh topics, searching again | 5 | 1 | 0.07 |

The rule for keeping it was set before the fresh topics were run: retrieve more targets and place at least as many in the top 10. The full output is in `loop_output.txt` and `fresh_output.txt`.

To run the tests again:

```bash
python3 evaluate.py         # first 15 queries
python3 evaluate.py --new   # 10 new queries
python3 evaluate_loop.py    # searching again, 31 earlier queries
python3 evaluate_fresh.py   # searching again, 6 fresh topics
```

The saved results are in `results/`, and the relevance scores for the new queries are in `to_score_new.csv`. A new run can give slightly different results, because the LLM and OpenAlex change over time.

## Limits

- The agent can miss papers that OpenAlex does not list or that its searches do not reach.
- It reads titles and abstracts, not full papers.
- The baseline files hold scores and target ranks for each query. The full top 10 lists from Find Papers and Google Scholar were not saved.
- Papers with fewer than five citations get a middle co-citation score, because there is too little data to judge them.
- The web page is for use on your own computer. It is not set up to be a public website.

## AI use

The code was written with the help of Claude (Anthropic).
