"""Build the MangoLab notebook that serves the 4-bit Gemma 4 E4B (competition QAT checkpoint) with vLLM behind an
API-key-protected Cloudflare tunnel.  ->  notebooks/serve_mangolab.ipynb

MangoLab = university H200 MIG slice: ~15 GiB per-user GPU limit (watchdog kills at ~16 GiB), shared with others,
NCCL broken (gloo works), expandable_segments unsupported, system Python without headers / ensurepip, home reset per
runtime. The fixes are the ones validated in the competition (tools/build_colab_all.py --target mangolab); the
server runs from a uv-managed CPython 3.12 venv, whose bundled headers let Triton compile without the CPATH hack.
"""
import json
from pathlib import Path

CONFIG_COMMON = r'''# === 1. CONFIG ===
from pathlib import Path
import os, sys, subprocess, shutil, time, json, re, secrets, urllib.request
HOME = Path.home()
WORK = Path.cwd() / "g4a-serve"; WORK.mkdir(exist_ok=True)   # project folder: persists across runtimes (home does not)
os.environ["UV_PYTHON_INSTALL_DIR"] = str(WORK / "uv-python")   # uv's CPython + download cache survive runtime resets
os.environ["UV_CACHE_DIR"] = str(WORK / "uv-cache")
VLLM_VERSION, TRANSFORMERS_VERSION = "0.22.1", "5.10.2"   # same stack as the Colab server
'''

VARIANTS = {
    "serve_mangolab.ipynb": ('''MODEL_SOURCE = "kaggle"
KAGGLE_MODEL = "google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2"   # the competition's 4-bit QAT checkpoint
SERVED_NAME  = "gemma4-e4b-q4"          # laptop uses --model openai/gemma4-e4b-q4
MAX_LENS     = [65536, 32768]          # 64k covers every P1 rollout (p99 ~28k, max ~57k); below 131072 = recorded deviation
KV_BYTES     = 2 * 1024 ** 3           # fixed KV cache (skips vLLM's memory profiling); 64k tokens of E4B KV < 2 GiB
GPU_UTIL     = 0.18                    # ~13 GiB total, under the ~14.7 GiB per-user limit (competition: 0.169 + 1 GiB KV)
OLD_MODEL    = Path.cwd() / "g4a_mango/kin/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2"   # competition download
print("work dir:", WORK)
''', "MangoLab: serve 4-bit Gemma 4 E4B for the paper (P1q)"),
    "serve_mangolab_e2b.ipynb": ('''MODEL_SOURCE = "hf"
HF_MODEL     = "google/gemma-4-E2B-it"  # bf16, Dente et al.'s precision (public, no token needed)
SERVED_NAME  = "gemma4-e2b"             # laptop uses --model openai/gemma4-e2b
MAX_LENS     = [131072, 65536]         # their --max-model-len first; 65536 = recorded deviation
KV_BYTES     = int(2.5 * 1024 ** 3)    # fixed KV cache (skips vLLM's memory profiling)
GPU_UTIL     = 0.18                    # ~13 GiB total, under the ~14.7 GiB per-user limit
OLD_MODEL    = WORK / "model-e2b"
print("work dir:", WORK)
''', "MangoLab: serve bf16 Gemma 4 E2B for the paper (V2 calibration)"),
}


SETUP = r'''# === 2. SETUP (~10-20 min first time): Kaggle login, uv Python 3.12 venv, vLLM, model, cloudflared ===
# Kaggle credentials: upload kaggle.json to this folder (or ~/.kaggle/). Never printed.
if MODEL_SOURCE == "kaggle":
    kj = HOME / ".kaggle/kaggle.json"
    if not kj.exists():
        cands = sorted(Path.cwd().glob("kaggle*.json")) + sorted(HOME.glob("kaggle*.json"))
        if not cands:
            raise SystemExit("Upload your kaggle.json into this notebook's folder (file browser, Upload) and re-run this cell.")
        kj.parent.mkdir(exist_ok=True); shutil.move(str(cands[0]), kj)
    os.chmod(kj, 0o600); print("kaggle.json in place")

def run(cmd, **kw):
    print("$", " ".join(map(str, cmd))[:160], flush=True)
    return subprocess.run(list(map(str, cmd)), check=True, **kw)

UV = shutil.which("uv") or str(HOME / ".local/bin/uv")
if not Path(UV).exists():
    try:
        run([sys.executable, "-m", "pip", "install", "-q", "--user", "uv"])
    except Exception:   # no pip in this Python: uv's standalone installer (to ~/.local/bin)
        run(["sh", "-c", "wget -qO- https://astral.sh/uv/install.sh | sh"])
    UV = str(HOME / ".local/bin/uv")
VENV = WORK / "venv"; PY = VENV / "bin/python"

def has_headers(py):
    inc = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['include'])"],
                         capture_output=True, text=True).stdout.strip()
    return bool(inc) and Path(inc, "Python.h").exists()

if VENV.exists() and not has_headers(PY):   # also catches a venv whose Python vanished with a runtime reset
    print("existing venv has no working Python with C headers - rebuilding it on uv's own CPython")
    shutil.rmtree(VENV)
if not VENV.exists():   # only-managed: uv's standalone CPython (ships Python.h), never the system /usr/bin/python3.12
    run([UV, "venv", "--python", "3.12", "--managed-python", str(VENV)])
run([UV, "pip", "install", "-q", "--python", str(PY), f"vllm=={VLLM_VERSION}", f"transformers=={TRANSFORMERS_VERSION}", "kaggle", "ninja"])
inc = subprocess.run([str(PY), "-c", "import sysconfig; print(sysconfig.get_paths()['include'])"], capture_output=True, text=True).stdout.strip()
assert Path(inc, "Python.h").exists(), f"no Python.h in the venv's CPython ({inc})"
print("venv CPython has C headers:", inc)

MDIR = OLD_MODEL if (OLD_MODEL / "config.json").exists() else WORK / "model"   # reuse an earlier download
if MODEL_SOURCE == "hf" and not (MDIR / "config.json").exists():
    MDIR = OLD_MODEL; MDIR.mkdir(exist_ok=True)
    run([PY, "-c", f"from huggingface_hub import snapshot_download; snapshot_download({HF_MODEL!r}, local_dir={str(MDIR)!r})"])
print("model dir:", MDIR)
if not (MDIR / "config.json").exists():
    MDIR.mkdir(exist_ok=True)
    run([VENV / "bin/kaggle", "models", "instances", "versions", "download", KAGGLE_MODEL, "-p", MDIR, "--untar"])
    cfg = sorted(MDIR.rglob("config.json"))[0]
    if cfg.parent != MDIR:
        for p in cfg.parent.iterdir():
            shutil.move(str(p), str(MDIR / p.name))
print("model:", round(sum(f.stat().st_size for f in MDIR.rglob("*") if f.is_file()) / 1e9, 1), "GB")

CF = WORK / "cloudflared"
if not CF.exists():
    run(["wget", "-q", "-O", CF, "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"])
    CF.chmod(0o755)
print(subprocess.run([str(PY), "-c", "import vllm, transformers, torch; print('vllm', vllm.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__)"],
                     capture_output=True, text=True).stdout)
'''

PREFLIGHT = r'''# === 3. GPU PREFLIGHT: virtual-GPU workarounds from the competition (gloo instead of NCCL, no expandable segments) ===
import sysconfig
PATCH = """import os, sys
_ON = {"torch.distributed": os.environ.get("G4A_FORCE_GLOO") == "1",          # gloo instead of NCCL (1-GPU world group)
       "vllm.platforms.interface": os.environ.get("G4A_NO_PIN") == "1"}       # no page-locked host buffers
if any(_ON.values()):
    import importlib.abc, importlib.machinery
    def _patch(name, m):
        if name == "torch.distributed":
            orig = m.is_backend_available
            m.is_backend_available = lambda b, orig=orig: False if str(b).lower() == "nccl" else orig(b)
        else:
            m.Platform.is_pin_memory_available = classmethod(lambda cls: False)
    class _F(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if not _ON.get(name):
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            ex = spec.loader.exec_module
            def exec_module(m, ex=ex, name=name):
                ex(m)
                _patch(name, m)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, _F())
"""
sp = Path(subprocess.run([str(PY), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], capture_output=True, text=True).stdout.strip())
(sp / "g4a_vgpu_patch.py").write_text(PATCH); (sp / "g4a_vgpu_patch.pth").write_text("import g4a_vgpu_patch\n")
ENV = dict(os.environ, PATH=f"{VENV}/bin:" + os.environ.get("PATH", ""),   # venv tools (ninja for JIT kernels)
           G4A_FORCE_GLOO="1", G4A_NO_PIN="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False",
           PYTORCH_ALLOC_CONF="expandable_segments:False")
chk = subprocess.run([str(PY), "-c", "import torch, torch.distributed as d; print(d.is_backend_available('nccl'), torch.cuda.is_available())"],
                     env=ENV, capture_output=True, text=True)
print("nccl disabled / cuda available:", chk.stdout.strip(), chk.stderr[-300:])
used = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout
print("GPU:", used.strip(), "(other users' jobs count against the slice, not against your limit)")
'''

SERVE = r'''# === 4. SERVE (~3-8 min): vLLM in the background (survives this cell), first max_model_len that fits ===
API_KEY = secrets.token_urlsafe(24)
(WORK / "api_key").write_text(API_KEY); os.chmod(WORK / "api_key", 0o600)
subprocess.run(["pkill", "-u", str(os.getuid()), "-f", "[v]llm serve"], capture_output=True); time.sleep(5)

def start(max_len, extra):
    log = WORK / f"vllm_{max_len}{'_lmonly' if extra else ''}.log"
    cmd = [str(VENV / "bin/vllm"), "serve", str(MDIR), "--served-model-name", SERVED_NAME, "--host", "127.0.0.1",
           "--port", "8000", "--api-key", API_KEY, "--max-model-len", str(max_len), "--reasoning-parser", "gemma4",
           "--kv-cache-memory-bytes", str(KV_BYTES), "--gpu-memory-utilization", str(GPU_UTIL),
           "--max-num-seqs", "16", "--max-num-batched-tokens", "4096", *extra]
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    return p, log

def ready(p, timeout=1500):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return False
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5); return True
        except Exception:
            time.sleep(10)
    return False

USED_LEN = None
for max_len in MAX_LENS:
    for extra in (["--language-model-only"], []):
        proc, logf = start(max_len, extra)
        if ready(proc):
            USED_LEN = max_len; break
        root = [l for l in logf.read_text(errors="replace").splitlines()
                if re.search(r"\w+Error: |Error in |not supported|out of memory", l) and "Engine core initialization failed" not in l]
        print(f"no start at max_len={max_len} {extra}: {(root or ['? see ' + logf.name])[-1].strip()[-300:]}")
        proc.kill(); time.sleep(10)
    if USED_LEN:
        break
assert USED_LEN, "vLLM did not start - see the last lines of the newest vllm_*.log in " + str(WORK)
print(f"vLLM ready: {SERVED_NAME}, max_model_len={USED_LEN}" + ("" if USED_LEN == 131072 else "  (DEVIATION: record it)"))
print(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout)
'''

TUNNEL = r'''# === 5. TUNNEL: Cloudflare quick tunnel + end-to-end test. Copy the two printed lines to the laptop. ===
tlog = WORK / "tunnel.log"
subprocess.run(["pkill", "-u", str(os.getuid()), "-f", "[c]loudflared tunnel"], capture_output=True)
tunnel = subprocess.Popen([str(CF), "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
                          stdout=open(tlog, "w"), stderr=subprocess.STDOUT, start_new_session=True)
URL = None
for _ in range(60):
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", tlog.read_text())
    if m:
        URL = m.group(0); break
    time.sleep(2)
assert URL, "tunnel did not come up: " + tlog.read_text()[-1500:]
time.sleep(5)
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
print("\n=== Copy these two lines into the endpoint file on the laptop ===")
print(f"G4A_Q_BASE_URL={URL}/v1")
print(f"LLM_Q_API_KEY={API_KEY}")
print(f"# model: openai/{SERVED_NAME}  max_model_len={USED_LEN}  vllm={VLLM_VERSION}")
'''

KEEP = r'''# === 6. KEEP RUNNING while the laptop runs P1q (server and tunnel run in the background either way) ===
while True:
    if proc.poll() is not None:
        print("!!! vLLM exited:"); print(logf.read_text()[-2000:]); break
    if tunnel.poll() is not None:
        print("!!! tunnel exited - re-run cell 5 and copy the new lines to the laptop"); break
    g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print(time.strftime("%H:%M:%S"), "| GPU", g, flush=True)
    time.sleep(120)
'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
        compile(src, "<cell>", "exec")
    return c


outdir = Path(__file__).resolve().parents[1]
for fname, (cfg, title) in VARIANTS.items():
    md = (f"# {title}\n"
          "1. Upload `kaggle.json` into this folder (4-bit E4B only). 2. Run the cells in order. 3. Paste the two lines "
          "from cell 5 to the endpoint file on the laptop. 4. Leave cell 6 running. The server and tunnel keep running in the background.")
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": [cell(md, "markdown"), cell(CONFIG_COMMON + cfg), cell(SETUP), cell(PREFLIGHT), cell(SERVE), cell(TUNNEL),
                    cell(KEEP)]}
    (outdir / fname).write_text(json.dumps(nb, indent=1))
    print("wrote", outdir / fname)
