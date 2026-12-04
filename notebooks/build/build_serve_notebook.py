"""Build the Colab notebook that serves a Gemma 4 model with vLLM behind an API-key-protected Cloudflare tunnel.

  python3 notebooks/build/build_serve_notebook.py  ->  notebooks/serve_gemma4.ipynb
The laptop runs Dente et al.'s pipeline against the printed endpoint (LLM_API_KEY + --base-url).
"""
import json
from pathlib import Path

CONFIG = r'''# === CONFIG (edit if needed) ===
MODEL_REPO   = "google/gemma-4-E4B-it"   # bf16, as in Dente et al.; E2B: "google/gemma-4-E2B-it"
SERVED_NAME  = "gemma4-e4b"              # API model name -> laptop uses --model openai/gemma4-e4b
VLLM_VERSION = "0.22.1"                  # their vLLM version
TRANSFORMERS_VERSION = "5.10.2"          # patch release current at vLLM 0.22.1 release (5.10.0 was yanked)
MAX_LEN      = 131072                    # their --max-model-len; falls back to 65536 (logged) if KV does not fit
GPU_UTIL     = 0.92
'''

SETUP = r'''import subprocess, sys, shutil, os
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout
except FileNotFoundError:
    raise SystemExit("This runtime has NO GPU. Runtime > Change runtime type > L4 GPU (or A100) > Save, then Run all again.")
print(out)
if not any(g in out for g in ("L4", "A100", "H100")):
    raise SystemExit("Need an L4 (24 GB) or larger: Runtime > Change runtime type > L4 GPU.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}"], check=True)
if not shutil.which("cloudflared") and not os.path.exists("/usr/local/bin/cloudflared"):
    subprocess.run(["wget", "-q", "-O", "/usr/local/bin/cloudflared",
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], check=True)
    os.chmod("/usr/local/bin/cloudflared", 0o755)
print(subprocess.run([sys.executable, "-c", "import vllm, transformers; print('vllm', vllm.__version__, '| transformers', transformers.__version__)"], capture_output=True, text=True).stdout)
'''

SERVE = r'''import secrets, subprocess, time, urllib.request, os
API_KEY = secrets.token_urlsafe(24)   # new key per session; only you see it

def start(max_len):
    log = open(f"/content/vllm_{max_len}.log", "w")
    cmd = ["vllm", "serve", MODEL_REPO, "--served-model-name", SERVED_NAME, "--host", "127.0.0.1", "--port", "8000",
           "--api-key", API_KEY, "--max-model-len", str(max_len), "--gpu-memory-utilization", str(GPU_UTIL),
           "--reasoning-parser", "gemma4"]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log.name

def wait_ready(proc, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            return True
        except Exception:
            time.sleep(10)
    return False

USED_LEN = MAX_LEN
proc, logf = start(MAX_LEN)
if not wait_ready(proc):
    print(open(logf).read()[-3000:])
    print(f"\n!!! vLLM did not start at max_len={MAX_LEN}; retrying at 65536 (DEVIATION from Dente et al. - record it)")
    proc.kill(); time.sleep(10)
    USED_LEN = 65536
    proc, logf = start(USED_LEN)
    if not wait_ready(proc):
        print(open(logf).read()[-3000:]); raise SystemExit("vLLM failed to start - send me the log above")
print(f"vLLM ready: {MODEL_REPO} as {SERVED_NAME}, max_model_len={USED_LEN}")
'''

TUNNEL = r'''import re, json, subprocess, time, urllib.request
tlog = open("/content/tunnel.log", "w")
tunnel = subprocess.Popen(["cloudflared", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                          stdout=tlog, stderr=subprocess.STDOUT)
URL = None
for _ in range(60):
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("/content/tunnel.log").read())
    if m:
        URL = m.group(0); break
    time.sleep(2)
assert URL, "tunnel did not come up: " + open("/content/tunnel.log").read()[-2000:]
time.sleep(5)
# end-to-end test THROUGH the tunnel, with and without the key
ok = None
for attempt in range(24):   # a new trycloudflare name can take a minute to resolve; retry before giving up
    try:
        req = urllib.request.Request(URL + "/v1/chat/completions", method="POST",
              data=json.dumps({"model": SERVED_NAME, "max_tokens": 8, "messages": [{"role": "user", "content": "Say OK."}]}).encode(),
              headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
        ok = json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]
        break
    except Exception as e:
        last = e; time.sleep(5)
print("test via tunnel:", ok if ok is not None else f"not reachable from here yet ({str(last)[:80]}) - test it from the laptop")
try:
    urllib.request.urlopen(URL + "/v1/models", timeout=30); print("!!! endpoint open without key")
except urllib.error.HTTPError as e:
    print("without key -> rejected (good):", str(e)[:60])
except Exception as e:
    print("without-key check skipped:", str(e)[:60])
print("\n=== Copy these two lines into ~/.config/g4a-paper/endpoint.env on the laptop ===")
print(f"G4A_BASE_URL={URL}/v1")
print(f"LLM_API_KEY={API_KEY}")
print(f"# model: openai/{SERVED_NAME}   max_model_len={USED_LEN}   vllm={VLLM_VERSION}")
'''

KEEP = r'''# Keep this cell running while the laptop runs experiments (the tab must stay open).
import time, subprocess, re
while True:
    if proc.poll() is not None:
        print("!!! vLLM exited"); print(open(logf).read()[-2000:]); break
    if tunnel.poll() is not None:
        print("!!! tunnel exited - re-run the tunnel cell and update endpoint.env on the laptop"); break
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    tail = open(logf).read()[-4000:]
    m = re.findall(r"Running: (\d+) reqs.*?Waiting: (\d+) reqs", tail)
    print(time.strftime("%H:%M:%S"), "| GPU", gpu, "| running/waiting", m[-1] if m else "-", flush=True)
    time.sleep(60)
'''

def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c

md = ("# Serve Gemma 4 for the paper experiments (Colab L4)\n"
      "Run the cells top to bottom. Cell 4 prints two lines: paste them into `~/.config/g4a-paper/endpoint.env` "
      "on the laptop (or into the chat). Keep cell 5 running and the tab open while experiments run.")
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [cell(md, "markdown"), cell(CONFIG), cell(SETUP), cell(SERVE), cell(TUNNEL), cell(KEEP)]}
for c in nb["cells"]:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "<cell>", "exec")
out = Path(__file__).resolve().parents[1] / "serve_gemma4.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
