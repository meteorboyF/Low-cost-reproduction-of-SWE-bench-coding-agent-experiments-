"""Resource, throughput and reliability numbers for the methods paper, from the P1/P1q records and driver logs.
  python analysis/resources.py   ->  analysis/RESOURCES.md
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "runs"
OUT = Path(__file__).resolve().parent / "RESOURCES.md"


def q(a, p):
    return float(np.quantile(a, p)) if len(a) else float("nan")


def records(tag):
    out = []
    for f in glob.glob(str(RUNS / tag / f"*_{tag}-*" / "tasks" / "*.json")):
        out.append(json.load(open(f)))
    return out


def eval_seconds(tag):
    s = []
    for f in glob.glob(str(RUNS / tag / f"*_{tag}-*" / "logs/run_evaluation/*/*/*/timing.json")):
        s.append(json.load(open(f))["eval_seconds"])
    return s


def driver_logs(tag):
    return sorted(glob.glob(str(RUNS / f"{tag}_driver*.log")))


def parse_logs(tag):
    pulls, free, task_done, infra, endpoint, pull_fail = [], [], [], {}, 0, 0
    for lf in driver_logs(tag):
        for line in open(lf, errors="replace"):
            m = re.search(r"\[pull\] \S+ \((\d+)s, (\d+) GB free\)", line)
            if m:
                pulls.append(int(m.group(1))); free.append(int(m.group(2)))
            m = re.search(r"\[task \d+/\d+\] \S+: done in (\d+)s", line)
            if m:
                task_done.append(int(m.group(1)))
            m = re.search(r"\[infra\] \S+ \S+: (\w+)", line)
            if m:
                infra[m.group(1)] = infra.get(m.group(1), 0) + 1
            endpoint += "[endpoint]" in line
            pull_fail += ("[pull] FAILED" in line) or ("[pull] try" in line)
    return dict(pulls=pulls, free=free, task_done=task_done, infra=infra, endpoint=endpoint, pull_fail=pull_fail)


def wall_time(tag):
    """Driver wall time per experiment from its logs: elapsed (first to last log line of each driver session) and the
    part spent waiting for a down server. Lines carry only HH:MM:SS, so a backwards jump > 1 h is a new day. A wait
    episode is a run of [endpoint] lines <= 330 s apart (the driver repeats the line every 300 s while waiting) and is
    counted until 300 s after its last line."""
    elapsed = down = 0
    for lf in driver_logs(tag):
        ts, ep, day, prev = [], [], 0, None
        for line in open(lf, errors="replace"):
            m = re.match(r"(\d\d):(\d\d):(\d\d) ", line)
            if not m:
                continue
            t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            if prev is not None and t < prev - 3600:
                day += 1
            prev = t
            ts.append(t + day * 86400)
            if "[endpoint]" in line:
                ep.append(ts[-1])
        if not ts:
            continue
        episodes = []
        for t in sorted(set(ep)):
            if episodes and t - episodes[-1][1] <= 330:
                episodes[-1][1] = t
            else:
                episodes.append([t, t])
        elapsed += ts[-1] - ts[0]
        down += sum(b - a + 300 for a, b in episodes)
    return elapsed / 3600, down / 3600


def main():
    L = ["# Resources, throughput and reliability (P1, P1q, V2 E2B)", ""]
    for tag, server in (("p1", "Colab L4 24 GB, bf16 E4B, vLLM 0.22.1, 131k ctx"),
                        ("p1q", "MangoLab H200 MIG slice (~15 GiB cap), 4-bit QAT E4B, vLLM 0.22.1, 64k ctx"),
                        ("v2e2b", "MangoLab H200 MIG slice (~15 GiB cap), bf16 E2B, vLLM 0.22.1, 131k ctx")):
        R = records(tag); ev = eval_seconds(tag); lg = parse_logs(tag)
        solve = [r.get("solve_seconds") or 0 for r in R]
        ptok = [r.get("prompt_tokens") or 0 for r in R]; ctok = [r.get("completion_tokens") or 0 for r in R]
        L += [f"## {tag.upper()} — {server}", "",
              f"- Rollouts: {len(R)} ({len(set(r['instance_id'] for r in R))} tasks)",
              f"- Rollout wall time (s): median {q(solve, .5):.0f}, p90 {q(solve, .9):.0f}, max {max(solve):.0f}; "
              f"total {sum(solve) / 3600:.0f} rollout-hours (concurrent)",
              f"- Tokens per rollout: prompt median {q(ptok, .5) / 1000:.0f}k (p90 {q(ptok, .9) / 1000:.0f}k), "
              f"completion median {q(ctok, .5) / 1000:.1f}k (p90 {q(ctok, .9) / 1000:.1f}k); "
              f"total {sum(ptok) / 1e6:.0f}M prompt + {sum(ctok) / 1e6:.1f}M completion",
              f"- Grading (Docker, official spec) per non-empty patch (s): n={len(ev)}, median {q(ev, .5):.0f}, "
              f"p90 {q(ev, .9):.0f}",
              f"- Task wall time (all cell-runs of a task, rollout + grading, s): median {q(lg['task_done'], .5):.0f}, "
              f"p90 {q(lg['task_done'], .9):.0f}",
              f"- Image pulls: n={len(lg['pulls'])}, median {q(lg['pulls'], .5):.0f} s, p90 {q(lg['pulls'], .9):.0f} s; "
              f"lowest free disk seen {min(lg['free']) if lg['free'] else 'n/a'} GB",
              "- Driver wall time: {:.1f} h elapsed, ~{:.1f} h waiting for a down server, ~{:.1f} h active".format(
                  *wall_time(tag), wall_time(tag)[0] - wall_time(tag)[1]),
              f"- Reliability: endpoint-down log lines {lg['endpoint']}, pull failures/retries {lg['pull_fail']}, "
              f"rollouts retried as infrastructure {sum(lg['infra'].values())} {lg['infra']}", ""]
    L += ["## Interruptions handled (from PREREG amendments / logs)", "",
          "- Colab session ended (24 h limit) mid-P1 → driver paused, resumed on a new session/URL.",
          "- Laptop reboot (unknown cause) → both drivers stopped; resumed from per-task records.",
          "- DNS outage (~1 h) → 38 P1q tasks failed to pull; re-run after the pull-retry fix.",
          "- Cloudflare 100 s first-byte limit (HTTP 524) → streaming transport.",
          "- Intermittent vLLM `InternalServerError` on one task (MangoLab) → retried as infrastructure.", ""]
    OUT.write_text("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
