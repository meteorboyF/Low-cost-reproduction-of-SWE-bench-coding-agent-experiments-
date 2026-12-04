"""Scripted OpenAI-compatible chat server for GPU-free plumbing tests of the mini-swe-agent rollout path.

  python3 tools/fake_openai.py --port 8999
Turn k of a conversation (k = number of assistant messages already in the request) gets SCRIPT[k]:
probe the interpreter (BASH_ENV -> testbed env), make a harmless edit, then submit the diff.
"""
import argparse, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = [
    "THOUGHT: check the environment.\n\n```mswea_bash_command\ncd /testbed && which python && python -c \"import sys; print('PY', sys.executable)\" && git status --short | head -3\n```",
    "THOUGHT: make a harmless edit.\n\n```mswea_bash_command\ncd /testbed && echo '# swepipe docker plumbing test' >> setup.py && git diff --stat\n```",
    "THOUGHT: write the patch file.\n\n```mswea_bash_command\ncd /testbed && git diff -- setup.py > patch.txt && cat patch.txt\n```",
    "THOUGHT: submit.\n\n```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt\n```",
]

import os
if os.environ.get("FAKE_SCENARIO") == "twoblocks":   # P2 plumbing: first reply carries two command blocks
    SCRIPT = ["THOUGHT: two commands at once.\n\n```mswea_bash_command\ncd /testbed && echo FIRST_RAN\n```\n\n"
              "```mswea_bash_command\necho SECOND_RAN\n```"] + SCRIPT[1:]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):   # health check used by run_taskmajor.py
        data = json.dumps({"object": "list", "data": [{"id": "fake", "object": "model", "max_model_len": 131072}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        k = sum(1 for m in body.get("messages", []) if m.get("role") == "assistant")
        text = SCRIPT[min(k, len(SCRIPT) - 1)]
        if body.get("stream"):   # OpenAI-style SSE: content chunk, finish chunk, usage chunk, [DONE]
            base = {"id": "fake", "object": "chat.completion.chunk", "created": int(time.time()), "model": body.get("model", "fake")}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
                      dict(base, choices=[], usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})]
            payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            data = payload.encode()
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
            return
        out = {"id": "fake", "object": "chat.completion", "created": int(time.time()), "model": body.get("model", "fake"),
               "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8999)
    ThreadingHTTPServer(("127.0.0.1", ap.parse_args().port), H).serve_forever()
