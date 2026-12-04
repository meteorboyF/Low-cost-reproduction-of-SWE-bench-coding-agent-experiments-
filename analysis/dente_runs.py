"""Re-analysis of Dente et al. 2026 run bundle: runs per (model, arm, think, temp); all-run mean vs the paper's bracket.

  python3 analysis/dente_runs.py [--arms miniswe,oracle-k,oracle-trigcache,miniswe50-loc,miniswe50-loc-repro]
Bracket (their pass_at_1_3run_table.py): miniswe* = worst 3 runs, oracle* = best 3 runs, think-mode only.
"""
import argparse, json, re, statistics as st
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "external/who-should-own-the-loop/results"

def parse(name):
    p = name.split("_")
    if len(p) < 5 or not p[0].startswith("swebench"):
        return None
    arm, model, flags = p[1], p[2], p[3]
    m = re.match(r"t([\d.]+)-(think|nothink)", flags)
    return re.sub(r"\d+$", "", arm), arm, model, (m.group(1) if m else "?"), (m.group(2) if m else "?")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="miniswe,miniswe50-loc,miniswe50-loc-repro,oracle-k,oracle-trigcache")
    a = ap.parse_args()
    want = a.arms.split(",")
    g = defaultdict(list)
    for d in sorted(RES.iterdir()):
        m = d / "metrics.json"
        pr = parse(d.name) if d.is_dir() and not d.name.startswith("old") else None
        if not pr or not m.exists():
            continue
        strat, arm, model, temp, think = pr
        try:
            t = json.loads(m.read_text())["totals"]
        except Exception:
            continue
        if "resolved_rate" not in t:
            continue
        g[(model, strat, think, temp)].append((t["resolved_rate"] * 100, t["instances"], d.name))
    print(f"{'model':16s} {'arm':22s} {'think':7s} {'T':4s} {'n':>2s}  all-runs mean±sd   paper-bracket(3)  runs (sorted)")
    for (model, strat, think, temp), runs in sorted(g.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if strat not in want:
            continue
        rates = sorted(r[0] for r in runs)
        allm = st.mean(rates); sd = st.stdev(rates) if len(rates) > 1 else 0
        if think == "think":
            sel = rates[:3] if strat.startswith("miniswe") else rates[-3:]
            br = f"{st.mean(sel):5.1f}"
        else:
            br = "  excl"
        ns = sorted({r[1] for r in runs})
        print(f"{model:16s} {strat:22s} {think:7s} {temp:4s} {len(runs):2d}  {allm:5.1f} ± {sd:4.1f}       {br}          "
              f"{' '.join(f'{x:.1f}' for x in rates)}  (N={ns})")

if __name__ == "__main__":
    main()
