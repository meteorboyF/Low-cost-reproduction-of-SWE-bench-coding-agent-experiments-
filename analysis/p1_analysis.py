"""Pre-registered analysis of P1 (thinking / temperature, bf16 E4B) and P1q (4-bit vs bf16), as written in
docs/PREREG.md (P1, P1q, Amendments 1-3). Run:  python analysis/p1_analysis.py
Writes analysis/P1_RESULTS.md. Bootstrap seed fixed (2026); 10,000 task-clustered resamples.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path(__file__).resolve().parents[1] / "runs"
OUT = Path(__file__).resolve().parent / "P1_RESULTS.md"
DENTE_E4B_FREEFORM = 14.6  # their Table 2, 3 runs: 12.8 / 13.3 / 17.8
B = 10_000
rng = np.random.default_rng(2026)


def load(tag: str) -> pd.DataFrame:
    rows = []
    for d in sorted(glob.glob(str(RUNS / tag / f"*_{tag}-*"))):
        m = re.search(rf"_{tag}-([abc])-r(\d)$", d)
        if not m:
            continue
        cell, run = m.group(1), int(m.group(2))
        for f in glob.glob(f"{d}/tasks/*.json"):
            r = json.load(open(f))
            es = r.get("exit_status") or ""
            rows.append(dict(task=r["instance_id"], cell=cell, run=run, resolved=int(bool(r.get("resolved"))),
                             empty=int(not (r.get("model_patch") or "").strip()), exit=es,
                             malformed=r.get("malformed") or 0, turns=r.get("turns") or 0,
                             ptok=r.get("prompt_tokens") or 0, ctok=r.get("completion_tokens") or 0,
                             secs=r.get("solve_seconds") or 0.0))
    return pd.DataFrame(rows)


def task_means(df, cell):
    return df[df.cell == cell].groupby("task").resolved.mean()


def paired(df_x, cx, df_y, cy, level=0.95, tasks=None):
    """Mean over tasks of (task-mean in x) - (task-mean in y), in pp, with a task-clustered bootstrap CI."""
    x, y = task_means(df_x, cx), task_means(df_y, cy)
    common = x.index.intersection(y.index)
    if tasks is not None:
        common = common.intersection(tasks)
    d = (x[common] - y[common]).to_numpy() * 100
    idx = rng.integers(0, len(d), size=(B, len(d)))
    boots = d[idx].mean(axis=1)
    a = (1 - level) / 2
    return d.mean(), np.quantile(boots, a), np.quantile(boots, 1 - a), len(d)


def glmm(df, ref):
    """Mixed-effects logistic regression, task random intercept (variational Bayes, statsmodels)."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    from scipy.stats import norm
    m = BinomialBayesMixedGLM.from_formula(f"resolved ~ C(cell, Treatment('{ref}'))", {"task": "0 + C(task)"}, df)
    r = m.fit_vb()
    out = {}
    for name, mean, sd in zip(r.model.exog_names, r.fe_mean, r.fe_sd):
        if "T." in name:
            z = mean / sd
            out[name.split("T.")[1].rstrip("]")] = (mean, sd, 2 * (1 - norm.cdf(abs(z))))
    return out


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * p))
        adj[k] = running
    return adj


def secondary(df):
    g = df.groupby("cell")
    t = pd.DataFrame({
        "resolved %": g.resolved.mean() * 100,
        "empty patch %": g.empty.mean() * 100,
        "early submit (Submitted, empty) %": df[df.exit == "Submitted"].groupby("cell").empty.sum() / g.size() * 100,
        "RepeatedFormatError %": df.assign(rfe=df.exit.eq("RepeatedFormatError")).groupby("cell").rfe.mean() * 100,
        "malformed actions / rollout": g.malformed.mean(),
        "turns / rollout": g.turns.mean(),
        "prompt tok / rollout (k)": g.ptok.mean() / 1000,
        "completion tok / rollout (k)": g.ctok.mean() / 1000,
        "wall s / rollout": g.secs.mean(),
    })
    return t.round(1)


def main():
    p1, p1q = load("p1"), load("p1q")
    L = ["# P1 / P1q results (pre-registered analysis)", "",
         f"Data: P1 {len(p1)} rollouts ({p1.task.nunique()} tasks x {p1.groupby(['cell','run']).ngroups} cell-runs); "
         f"P1q {len(p1q)} rollouts ({p1q.task.nunique()} tasks x {p1q.groupby(['cell','run']).ngroups} cell-runs). "
         f"Infra exits left: P1 {int(p1.exit.str.startswith('error').sum())}, P1q {int(p1q.exit.str.startswith('error').sum())}. "
         f"Bootstrap: {B} task-clustered resamples, seed 2026.", ""]

    # ---- P1 per-run and per-cell ----
    L += ["## P1 — bf16 E4B, free-form (mini-swe-agent), 180 tasks", "",
          "| cell | thinking | T | runs (resolved / 180) | mean resolved % |", "|---|---|---|---|---|"]
    meta = {"a": ("on", "1.0"), "b": ("off", "1.0"), "c": ("off", "0.2")}
    means = {}
    for c in "abc":
        per = p1[p1.cell == c].groupby("run").resolved.sum().tolist()
        means[c] = p1[p1.cell == c].resolved.mean() * 100
        L.append(f"| {c} | {meta[c][0]} | {meta[c][1]} | {' / '.join(map(str, per))} | **{means[c]:.1f}** |")
    calib = means["a"] - DENTE_E4B_FREEFORM
    L += ["", f"**Calibration rule:** P1a = {means['a']:.1f}% vs Dente et al. {DENTE_E4B_FREEFORM}% → "
          f"difference {calib:+.1f} pp → {'EQUIVALENT (within ±5 pp)' if abs(calib) <= 5 else 'NOT within ±5 pp'}.", ""]

    # ---- P1 contrasts ----
    h1 = paired(p1, "b", p1, "a"); h2 = paired(p1, "c", p1, "b"); ca = paired(p1, "c", p1, "a")
    g_a, g_b = glmm(p1, "a"), glmm(p1, "b")
    raw_p = {"H1 (b−a)": g_a["b"][2], "H2 (c−b)": g_b["c"][2]}
    adj = holm(raw_p)
    L += ["| contrast | paired Δ (pp) | 95% CI (bootstrap) | GLMM log-odds (sd) | p | Holm p | registered band | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    v1 = ("FALSIFIED" if (h1[0] <= 2 and h1[2] < 5) else ("IN BAND" if 3 <= h1[0] <= 15 else "OUT OF BAND"))
    v2 = "IN BAND" if -3 <= h2[0] <= 6 else "OUT OF BAND"
    L.append(f"| H1: b − a (thinking off) | {h1[0]:+.1f} | [{h1[1]:+.1f}, {h1[2]:+.1f}] | {g_a['b'][0]:+.2f} ({g_a['b'][1]:.2f}) | "
             f"{raw_p['H1 (b−a)']:.3f} | {adj['H1 (b−a)']:.3f} | +3 to +15 | **{v1}** |")
    L.append(f"| H2: c − b (T 0.2 vs 1.0) | {h2[0]:+.1f} | [{h2[1]:+.1f}, {h2[2]:+.1f}] | {g_b['c'][0]:+.2f} ({g_b['c'][1]:.2f}) | "
             f"{raw_p['H2 (c−b)']:.3f} | {adj['H2 (c−b)']:.3f} | −3 to +6 | **{v2}** |")
    L.append(f"| (c − a, for the decision rule) | {ca[0]:+.1f} | [{ca[1]:+.1f}, {ca[2]:+.1f}] | {g_a['c'][0]:+.2f} ({g_a['c'][1]:.2f}) | "
             f"{g_a['c'][2]:.3f} | – | – | – |")
    best = max(means["b"], means["c"]) - means["a"]
    rule = ("≥ +10 pp → baseline sensitivity is the headline" if best >= 10 else
            "< +5 pp → **Dente et al.'s gap holds against this objection; the paper leads with RQ3–RQ6**" if best < 5 else
            "between +5 and +10 pp → intermediate (not pre-specified)")
    L += ["", f"**Decision rule:** max(P1b, P1c) − P1a = {best:+.1f} pp {rule}.", "",
          "### Secondary outcomes (P1, per rollout)", "", secondary(p1).to_markdown(), ""]

    # ---- P1q equivalence ----
    cw_tasks = set(p1q[p1q.exit.str.startswith("ContextWindow")].task)
    L += ["## P1q — 4-bit QAT E4B (MangoLab, 64k context) vs bf16 (P1)", "",
          "| cell | P1q runs (resolved / 180) | P1q mean % | P1 mean % | paired Δ q4 − bf16 (pp) | 90% CI | TOST ±5 pp | "
          "sensitivity (excl. context-window tasks) |", "|---|---|---|---|---|---|---|---|"]
    allin = True
    for c in "abc":
        per = p1q[p1q.cell == c].groupby("run").resolved.sum().tolist()
        d = paired(p1q, c, p1, c, level=0.90)
        ds = paired(p1q, c, p1, c, level=0.90, tasks=pd.Index(sorted(set(p1.task) - cw_tasks)))
        eq = (d[1] > -5) and (d[2] < 5); allin &= eq
        L.append(f"| {c} | {' / '.join(map(str, per))} | {p1q[p1q.cell == c].resolved.mean() * 100:.1f} | {means[c]:.1f} | "
                 f"{d[0]:+.1f} | [{d[1]:+.1f}, {d[2]:+.1f}] | {'EQUIVALENT' if eq else 'not shown'} | "
                 f"{ds[0]:+.1f} [{ds[1]:+.1f}, {ds[2]:+.1f}] (n={ds[3]}) |")
    L += ["", f"Context-window exits (64k cap) in P1q: {int(p1q.exit.str.startswith('ContextWindow').sum())} rollouts on "
          f"{len(cw_tasks)} task(s): {sorted(cw_tasks)}.", "",
          "**Decision rule:** " + ("all three cells equivalent → later phases may run on MangoLab 4-bit (+ one bf16 calibration "
                                   "cell per phase)." if allin else
                                   "not all three cells shown equivalent → **main comparisons stay on Colab bf16**; 4-bit results "
                                   "are reported for RQ1 only."), "",
          "### Secondary outcomes (P1q, per rollout)", "", secondary(p1q).to_markdown(), ""]
    OUT.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
