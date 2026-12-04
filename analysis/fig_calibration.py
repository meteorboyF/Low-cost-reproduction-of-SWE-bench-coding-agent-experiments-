"""Figure 2 of the MethodsX article: tasks resolved per run, published (Dente et al.) against the replication, with the
pre-registered equivalence bands. Counts are read from the run records; text uses STIX (Times-compatible, bundled with
matplotlib), matching the article's Times font.

  python analysis/fig_calibration.py --out fig2_calibration.pdf [--root DIR]      (needs matplotlib)
--root is the folder that holds runs/ and external/ (default: the folder above this script).

The script fails if any two labels, or a label and a data point, overlap.
"""
import argparse
import glob
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

N_TASKS = 180


def groups(root):  # label, directory, run-directory pattern, y position, published?, registered margin (pp)
    original = root / "external/who-should-own-the-loop/results"
    return [
        ("E4B published", original, "swebench-verified-easy_miniswe50_gemma4-e4b_*", 4.9, True, 5),
        ("E4B replication", root / "runs/p1", "*_p1-a-r*", 3.9, False, 5),
        ("E2B published", original, "swebench-verified-easy_miniswe50_gemma4-e2b_*", 2.0, True, 3),
        ("E2B replication", root / "runs/v2e2b", "*_v2e2b-a-r*", 1.0, False, 3),
    ]
BLUE, GREY_BAND = "#2C5D8F", "0.87"


def resolved_per_run(base, pattern):
    runs = []
    for d in sorted(glob.glob(str(base / pattern))):
        recs = [json.load(open(f)) for f in glob.glob(f"{d}/tasks/*.json")]
        assert len(recs) == N_TASKS, f"{d}: {len(recs)} records"
        runs.append(sum(bool(r.get("resolved")) for r in recs))
    assert len(runs) == 3, f"{base / pattern}: {len(runs)} runs"
    return runs


def overlaps(fig, ax, texts, points, bands):
    """Overlapping elements, in display coordinates: two labels, a label and a data point, or a label crossing the edge
    of a band (texts: Text/Legend artists; points: (x, y, radius_px); bands: (x0, y0, x1, y1) in data units)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(t.get_text() if hasattr(t, "get_text") else "legend", t.get_window_extent(r)) for t in texts]
    bad = [(a, b) for (a, ba), (b, bb) in combinations(boxes, 2) if ba.overlaps(bb)]
    for x0, y0, x1, y1 in bands:
        (bx0, by0), (bx1, by1) = ax.transData.transform([(x0, y0), (x1, y1)])
        for name, bb in boxes:
            inside = bx0 <= bb.x0 and bb.x1 <= bx1 and by0 <= bb.y0 and bb.y1 <= by1
            apart = bb.x1 < bx0 or bb.x0 > bx1 or bb.y1 < by0 or bb.y0 > by1
            if not (inside or apart):
                bad.append((name, "band edge"))
    for x, y, rad in points:
        px, py = ax.transData.transform((x, y))
        for name, bb in boxes:
            if bb.x0 - rad < px < bb.x1 + rad and bb.y0 - rad < py < bb.y1 + rad:
                bad.append((name, f"point at {x:.1f}%"))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fig2_calibration.pdf")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    GROUPS = groups(args.root.resolve())
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    })
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    texts, points, bands = [], [], []
    published_mean = {}
    for label, base, pattern, y, published, margin in GROUPS:
        runs = resolved_per_run(base, pattern)
        pct = [100 * n / N_TASKS for n in runs]
        mean = sum(pct) / 3
        model = label.split()[0]
        if published:
            published_mean[model] = mean
            band = (mean - margin, y - 1.0 - 0.78, mean + margin, y + 0.78)   # encloses the published and replication rows
            ax.fill_betweenx([band[1], band[3]], band[0], band[2], color=GREY_BAND, lw=0, zorder=0)
            bands.append(band)
        for i, p in enumerate(pct):  # equal results are stacked vertically so that every run stays visible
            same = [j for j, q in enumerate(pct) if q == p]
            yy = y + (same.index(i) - (len(same) - 1) / 2) * 0.30
            ax.plot(p, yy, "o", ms=5.5, mec="black" if published else BLUE, mfc="white" if published else BLUE,
                    mew=0.9, zorder=3)
            points.append((p, yy, 4))
        colour = "black" if published else BLUE
        ax.plot([mean, mean], [y - 0.27, y + 0.27], color=colour, lw=1.6, zorder=2)
        texts.append(ax.text(mean, y + 0.31 if published else y - 0.31, f"{mean:.1f}%", ha="center",
                             va="bottom" if published else "top", fontsize=8, color=colour))
    ax.set_xlim(0, 25)
    ax.set_ylim(0.05, 5.85)
    ax.set_xticks(range(0, 26, 5), [f"{v}%" for v in range(0, 26, 5)])
    ax.set_yticks([g[3] for g in GROUPS], [g[0] for g in GROUPS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Tasks resolved (% of 180)")
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
    handles = [
        Line2D([], [], ls="", marker="o", ms=5.5, mec="black", mfc="white", mew=0.9, label="published run"),
        Line2D([], [], ls="", marker="o", ms=5.5, mec=BLUE, mfc=BLUE, label="replication run"),
        Line2D([], [], color="black", lw=1.6, label="mean of three runs"),
        Patch(color=GREY_BAND, lw=0, label="pre-registered equivalence band"),
    ]
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, frameon=True,
                    fancybox=False, edgecolor="black", fontsize=8, handlelength=1.4, columnspacing=1.4)
    leg.get_frame().set_linewidth(0.6)
    fig.tight_layout()
    texts += [ax.xaxis.label, leg] + ax.get_yticklabels() + ax.get_xticklabels()
    bad = overlaps(fig, ax, texts, points, bands)
    if bad:
        raise SystemExit(f"overlapping elements: {bad}")
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {args.out}; no overlapping elements; published means {published_mean}")


if __name__ == "__main__":
    main()
