"""A stand-in llama-server for tests/test_ondemand.py: no model, no GPU.

Takes llama-server's -m, --host and --port (and ignores the rest). The "model file" is a JSON file:
{"start_delay": seconds before it listens, "exit": an exit code to fail with at start}. A missing
file fails the start, as llama-server does. GET /health answers once listening; any POST answers
{"model_file", "pid"} after the body's "delay" seconds, or three server-sent events with "stream"
("gap" seconds apart). HEAD answers headers only.
"""
import argparse
import http.server
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("-m", required=True)
parser.add_argument("--host", required=True)
parser.add_argument("--port", type=int, required=True)
args, _ = parser.parse_known_args()

try:
    with open(args.m, encoding="utf-8") as f:
        spec = json.load(f)
except OSError as e:
    print(f"fake: cannot load {args.m}: {e}", flush=True)
    sys.exit(1)
if spec.get("exit") is not None:
    sys.exit(spec["exit"])
time.sleep(spec.get("start_delay", 0))


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            return self._json({"status": "ok"})
        self._json({"path": self.path, "model_file": os.path.basename(args.m), "pid": os.getpid()})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        time.sleep(body.get("delay", 0))
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(3):
                self.wfile.write(f"data: {i}\n\n".encode())
                self.wfile.flush()
                time.sleep(body.get("gap", 0.05))
            return
        self._json({"path": self.path, "model_file": os.path.basename(args.m), "pid": os.getpid(),
                    "host": self.headers.get("Host"), "authorization": self.headers.get("Authorization")})


server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
server.daemon_threads = True
server.serve_forever()
