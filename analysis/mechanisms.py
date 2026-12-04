"""RQ6 groundwork: how free-form E4B rollouts end, per setting (P1 bf16, P1q 4-bit) and in Dente et al.'s own E4B
free-form runs (thinking on, T 1.0). Zero GPU.  python analysis/mechanisms.py
-> analysis/MECHANISMS.md
"""
import glob
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "MECHANISMS.md"
CATS = ["resolved", "wrong patch", "submitted empty (gave up)", "format error: 2+ actions", "format error: 0 actions",
        "format error: other", "step limit", "context window", "other"]


def classify(r):
    es = r.get("exit_status") or ""
    patch = (r.get("model_patch") or "").strip()
    text = json.dumps(r.get("messages") or [])[-6000:]
    if r.get("resolved"):
        return "resolved"
    if es == "RepeatedFormatError":
        m = re.findall(r"found (\d+) actions", text)
        n = int(m[-1]) if m else -1
        return "format error: 2+ actions" if n >= 2 else ("format error: 0 actions" if n == 0 else "format error: other")
    if es.startswith("LimitsExceeded"):
        return "step limit"
    if es.startswith("ContextWindow"):
        return "context window"
    if es == "Submitted":
        return "wrong patch" if patch else "submitted empty (gave up)"
    return "other"


def ran_code(r):
    acts = " ".join(a for a in (r.get("actions") or []) if isinstance(a, str))
    return bool(re.search(r"\bpython3?\b|\bpytest\b|\./runtests|manage\.py\s+test", acts))


def summarise(label, files):
    c, n, code, turns = Counter(), 0, 0, []
    for f in files:
        r = json.load(open(f)); n += 1
        c[classify(r)] += 1; code += ran_code(r); turns.append(r.get("turns") or 0)
    row = [label, str(n)] + [f"{100 * c[k] / n:.1f}" for k in CATS] + [f"{100 * code / n:.1f}", f"{sum(turns) / n:.1f}"]
    return "| " + " | ".join(row) + " |"


def main():
    hdr = ["setting", "rollouts"] + [f"{k} %" for k in CATS] + ["ran python/tests %", "turns"]
    L = ["# How free-form E4B rollouts end (RQ6 groundwork)", "",
         "Share of rollouts by outcome. 'format error: 2+ actions' = mini-swe-agent's RepeatedFormatError after replies with "
         "two or more command blocks; 'submitted empty' = the agent submitted with no change; 'ran python/tests' = any "
         "executed command invoked python/pytest/the test runner.", "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    dente = ROOT / "external/who-should-own-the-loop/results"
    L.append(summarise("Dente et al. E4B (think on, T 1.0, bf16, L40S)",
                       glob.glob(str(dente / "swebench-verified-easy_miniswe50_gemma4-e4b_*/tasks/*.json"))))
    L.append(summarise("Dente et al. E2B (think on, T 1.0, bf16, L40S)",
                       glob.glob(str(dente / "swebench-verified-easy_miniswe50_gemma4-e2b_*/tasks/*.json"))))
    L.append(summarise("ours E2B bf16 (MangoLab): think on, T 1.0", glob.glob(str(ROOT / "runs/v2e2b/*_v2e2b-a-r*/tasks/*.json"))))
    for tag, model in (("p1", "bf16 (Colab L4)"), ("p1q", "4-bit (MangoLab)")):
        for cell, desc in (("a", "think on, T 1.0"), ("b", "think off, T 1.0"), ("c", "think off, T 0.2")):
            L.append(summarise(f"ours {model}: {desc}", glob.glob(str(ROOT / f"runs/{tag}/*_{tag}-{cell}-r*/tasks/*.json"))))
    OUT.write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
