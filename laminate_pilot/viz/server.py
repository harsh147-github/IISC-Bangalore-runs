"""Local live visualiser.  Run from laminate_pilot/:

    python viz/server.py            then open http://127.0.0.1:8765

Listens on this machine only.
"""
import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import engine

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()
NETS = {}
RUNS_DIR = None


def network(variant):
    if variant not in ("V0", "V1", "V2", "V3"):
        variant = "V2"
    if variant not in NETS:
        NETS[variant] = engine.Network(RUNS_DIR, variant)
    return NETS[variant]


def training_log(net):
    if not net.trained:
        return []
    path = engine.ROOT / net.source.split("  ")[0] / "log.csv"
    if not path.exists():
        return []
    rows = path.read_text().strip().split("\n")[1:]
    step = max(1, len(rows) // 200)
    return [[float(v) for v in r.split(",")[:3]] for r in rows[::step]]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        p = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            with LOCK:
                if url.path == "/api/frame":
                    codes = [int(c) for c in p.get("stack", "0,1,2,3,0,3").split(",")]
                    if not (3 <= len(codes) <= 10 and all(0 <= c <= 3 for c in codes)):
                        return self.send_error(400, "bad stack")
                    out = engine.frame(codes, p, int(p.get("ply", 0)), p.get("face", "top"),
                                       int(p.get("quantity", 0)) % 4,
                                       network(p.get("variant", "V2")))
                elif url.path == "/api/candidates":
                    out = engine.candidates()
                elif url.path == "/api/training":
                    out = training_log(network(p.get("variant", "V2")))
                else:
                    return self.send_error(404)
            self.send(json.dumps(out).encode())
        except (ValueError, KeyError) as exc:
            self.send_error(400, str(exc)[:100])


def main():
    global RUNS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs", help="folder with trained runs (default: runs/, then runs_demo/)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    RUNS_DIR = a.runs
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print("visualiser on", url, "(Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
