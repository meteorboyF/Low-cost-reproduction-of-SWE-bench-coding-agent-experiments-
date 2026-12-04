"""Build a 10-minute Colab test: can the whole paper pipeline (model + SWE-bench containers) run inside Colab,
with container images cached in Google Drive?  ->  notebooks/colab_apptainer_test.ipynb
Runs on a free CPU runtime (no compute units). Prints one RESULT line to paste back.
"""
import json
from pathlib import Path

CELLS = [
("markdown", "# Can Apptainer run inside Colab? (10-min test, CPU runtime is enough)\n"
             "Run all cells. Cell 6 asks for Google Drive access (needed for the speed test). "
             "Record the final **RESULT** line."),
("code", r'''import os, subprocess, shutil, time, json
R = {}
def sh(cmd, check=False):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and p.returncode: print(p.stdout[-1500:], p.stderr[-1500:])
    return p
R["nproc"] = os.cpu_count()
R["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
R["disk_free_gb"] = round(shutil.disk_usage("/content").free / 1e9, 1)
R["whoami"] = sh("whoami").stdout.strip()
R["userns"] = sh("cat /proc/sys/user/max_user_namespaces").stdout.strip()
R["os"] = sh(". /etc/os-release; echo $PRETTY_NAME").stdout.strip()
print(R)'''),
("code", r'''# install the official Apptainer 1.4.5 release (same version as the laptop)
t = time.time()
sh("wget -q -O /tmp/apptainer.deb https://github.com/apptainer/apptainer/releases/download/v1.4.5/apptainer_1.4.5_amd64.deb", check=True)
p = sh("apt-get install -y -q /tmp/apptainer.deb", check=True)
R["apptainer"] = sh("apptainer --version").stdout.strip() or "INSTALL FAILED"
print(R["apptainer"], f"({time.time()-t:.0f}s)")'''),
("code", r'''# basic exec + the writable-sandbox mode their code uses
sh("apptainer pull -F /content/alpine.sif docker://alpine:3.20", check=True)
R["exec_ok"] = sh("apptainer exec /content/alpine.sif echo OK").stdout.strip() == "OK"
sh("rm -rf /content/sbx; apptainer build -F --sandbox /content/sbx /content/alpine.sif", check=True)
p = sh("apptainer exec --writable --no-mount hostfs,home,cwd,tmp --cleanenv /content/sbx sh -c 'echo hi > /x && cat /x'", check=True)
R["writable_sandbox_ok"] = p.stdout.strip() == "hi"
print({k: R[k] for k in ("exec_ok", "writable_sandbox_ok")})
if not R["writable_sandbox_ok"]:
    print(p.stderr[-1500:])'''),
("code", r'''# a real SWE-bench image (same one the laptop tested): pull speed + run inside it
t = time.time()
p = sh("apptainer pull -F /content/sympy.sif docker://swebench/sweb.eval.x86_64.sympy_1776_sympy-19954", check=True)
dt = time.time() - t
size = os.path.getsize("/content/sympy.sif") / 1e6 if os.path.exists("/content/sympy.sif") else 0
R["swebench_pull_s"] = round(dt); R["swebench_sif_mb"] = round(size)
p = sh("apptainer exec /content/sympy.sif bash -lc 'cd /testbed && git log -1 --oneline && ls | head -3'")
R["swebench_exec_ok"] = p.returncode == 0 and len(p.stdout.strip()) > 0
print(R["swebench_pull_s"], "s,", R["swebench_sif_mb"], "MB, exec ok:", R["swebench_exec_ok"]); print(p.stdout[-500:], p.stderr[-500:])'''),
("code", r'''# Google Drive as the image cache: write + read speed
from google.colab import drive
drive.mount("/content/drive")
os.makedirs("/content/drive/MyDrive/g4a-paper/sif", exist_ok=True)
dst = "/content/drive/MyDrive/g4a-paper/sif/sweb.sympy__sympy-19954.sif"
t = time.time(); shutil.copy("/content/sympy.sif", dst); sh("sync"); w = time.time() - t
os.remove("/content/sympy.sif")
t = time.time(); shutil.copy(dst, "/content/sympy_back.sif"); r = time.time() - t
R["drive_write_MBps"] = round(size / max(w, 1e-3)); R["drive_read_MBps"] = round(size / max(r, 1e-3))
print("Drive write", R["drive_write_MBps"], "MB/s, read", R["drive_read_MBps"], "MB/s")'''),
("code", r'''print("RESULT " + json.dumps(R))'''),
]

def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
        compile(src, "<cell>", "exec")
    return c

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [cell(k, s) for k, s in CELLS]}
out = Path(__file__).resolve().parents[1] / "colab_apptainer_test.ipynb"
out.write_text(json.dumps(nb, indent=1)); print("wrote", out)
