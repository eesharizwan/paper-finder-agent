"""The web page for the paper finder agent.

Run:  python3 web.py
Then open http://localhost:8000 in your browser. Press Control + C to stop.
It runs only on your own computer, and your keys are never sent to the page.
"""
import json
import sys
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent import EXTRA_ROUNDS, run, save
from search import HERE, load_env

PORT = 8000
JOBS = {}                 # search id -> its progress and results
BUSY = threading.Lock()   # one search at a time, to respect the API limits


def for_page(paper):
    """Only the details the page needs."""
    return {
        "id": paper["id"], "title": paper["title"], "year": paper["year"],
        "authors": [a for a in paper["authors"] if a], "venue": paper["venue"],
        "citations": paper["citations"], "why": paper["why"],
        "relevance": paper["relevance"], "link": paper["doi"] or
        f"https://openalex.org/{paper['id']}",
        "linked": paper.get("cocitation"),
        "ranks": {m: paper["ranks"][m] for m in ("relevance", "cocitation")}
        if "ranks" in paper else None,
    }


def work(job, request, again):
    try:
        plan, ranked, removed = run(request, lambda text: job.update(stage=text.strip()),
                                    rounds=EXTRA_ROUNDS if again else 0)
        save(request, plan, ranked, removed)
        job["result"] = {
            "topic": plan["topic"], "criteria": plan["criteria"],
            "year_from": plan["year_from"], "year_to": plan["year_to"],
            "journal_only": plan["journal_only"], "exclude": plan["exclude"],
            "trusted": plan["trusted_papers"],
            "papers": [for_page(p) for p in ranked],
            "removed": [for_page(p) for p in removed],
        }
    except RuntimeError as error:
        job["error"] = str(error)
    except Exception:
        traceback.print_exc()
        job["error"] = "Something went wrong. The details are in the Terminal window."
    finally:
        BUSY.release()


class Page(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        """Refuse requests that other websites try to send to this computer."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return (host in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")
                and origin in (None, f"http://{host}"))

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "Open this page at localhost."})
        if self.path == "/":
            return self.reply(200, (HERE / "page.html").read_bytes(), "text/html")
        if self.path.startswith("/api/search/"):
            job = JOBS.get(self.path.rsplit("/", 1)[-1])
            if job:
                return self.reply(200, dict(job))
            return self.reply(404, {"error": "This search is gone. Search again."})
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.local() or "json" not in self.headers.get("Content-Type", ""):
            return self.reply(403, {"error": "Not allowed"})
        try:
            size = min(int(self.headers.get("Content-Length", 0)), 20000)
            data = json.loads(self.rfile.read(size))
            request = str(data["request"]).strip()[:2000]
            again = data.get("again") is True
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.reply(400, {"error": "The request could not be read."})
        if self.path != "/api/search" or not request:
            return self.reply(400, {"error": "Describe the papers you want first."})
        if not BUSY.acquire(blocking=False):
            return self.reply(409, {"error": "Another search is still running. "
                                             "Wait for it to finish, then try again."})
        name = uuid.uuid4().hex
        JOBS[name] = {"stage": "Reading your request"}
        while len(JOBS) > 30:
            JOBS.pop(next(iter(JOBS)))
        threading.Thread(target=work, args=(JOBS[name], request, again), daemon=True).start()
        self.reply(202, {"id": name})

    def log_message(self, *details):
        pass


if __name__ == "__main__":
    load_env()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Page)
    except OSError:
        sys.exit(f"Port {PORT} is already in use. Is the page already running?")
    print(f"Open http://localhost:{PORT} in your browser. Press Control + C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
