"""Task-major driver for the replication: one task image on disk at a time, every cell run on it together.

Why: the published SWE-bench images share only a 2.2 GB base (1.8–4.7 GB unique per task), so all 180 tasks need
~430 GB of Docker storage; the laptop has ~180 GB. Run-major order (theirs: one full pass per run) would keep every
image or re-download it for every run. Task-major order pulls each image ONCE per phase, runs all cells on it
concurrently (containers share the image), grades them, and removes the image. Side benefit: the cells of a task
run at the same time against the same server, so the paired comparison is as tight as it can be.

Reuses Dente et al.'s code unchanged where possible (MiniSweAgent, run_pipeline for rollouts + records + metrics,
the official swebench test specs + grader via swepipe.evaluator) with our Docker patch
(patches/). Run dirs follow their naming, so their table scripts and analysis/dente_runs.py read them.

  SWEPIPE_BACKEND=docker LLM_API_KEY=... .venv/bin/python ../../driver/run_taskmajor.py \
      --base-url https://<tunnel>/v1 --model openai/gemma4-e4b --tag p1 \
      --cells "a:think:def,b:nothink:def,c:nothink:0.2" --runs 3 --tasks-parallel 2

Resumable: re-running skips (task, cell-run) pairs already rolled out and graded; only unfinished tasks are pulled.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "external/who-should-own-the-loop"
sys.path.insert(0, str(REPO))

from rich.console import Console  # noqa: E402

from swepipe import evaluator  # noqa: E402
from swepipe.dataset import load_instances  # noqa: E402
from swepipe.llm import build_model_kwargs  # noqa: E402
from swepipe.miniswe import MiniSweAgent  # noqa: E402
from swepipe.pipeline import run_pipeline  # noqa: E402

QUIET = Console(file=open(os.devnull, "w"))
LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    with LOG_LOCK:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def parse_cells(spec: str, runs: int) -> list[dict]:
    """'a:think:def,d:nothink:def:fa,a2:think:def:r1' -> one dict per (cell, run).
    Optional extra fields: 'fa' = first-action parsing (P2); 'rN' = N runs for this cell (overrides --runs)."""
    out = []
    for item in spec.split(","):
        parts = item.split(":")
        name, think, temp = parts[:3]
        extra = parts[3:]
        reasoning = {"think": True, "nothink": False}[think]
        temperature = None if temp == "def" else float(temp)
        fa = "fa" in extra
        n = next((int(x[1:]) for x in extra if x.startswith("r") and x[1:].isdigit()), runs)
        for r in range(1, n + 1):
            out.append({"cell": name, "run": r, "reasoning": reasoning, "temperature": temperature,
                        "think": think, "temp_tag": temp, "first_action": fa})
    return out


def run_id_for(args, c: dict) -> str:
    model_slug = args.model.split("/")[-1]
    flags = f"t{c['temp_tag']}-{c['think']}{'-fa' if c.get('first_action') else ''}-nfull"
    # 5 underscore-separated parts, as their parse() expects; part 5 carries our tag instead of a timestamp
    return f"{args.dataset}_miniswe{args.max_steps}_{model_slug}_{flags}_{args.tag}-{c['cell']}-r{c['run']}"


def build_cell(args, c: dict) -> dict:
    model_kwargs, preset, temperature = build_model_kwargs(
        model=args.model, base_url=args.base_url, api_key=os.getenv("LLM_API_KEY") or "dummy",
        max_tokens=args.max_tokens, temperature=c["temperature"], reasoning=c["reasoning"])
    agent = MiniSweAgent(args.model, model_kwargs=model_kwargs, step_limit=args.max_steps,
                         command_timeout=None, given_files=False, trigger_cache=None)
    agent.first_action = bool(c.get("first_action"))   # P2 switch, per cell (patched miniswe reads it)
    run_id = run_id_for(args, c)
    config = {  # same keys as main.py for the miniswe arm (+ our driver fields)
        "dataset": args.dataset, "repo_filter": None, "agent": "miniswe", "oracle_edit": None,
        "oracle_attempts": None, "trigger_attempts": None, "feedback_attempts": None, "diagnose": None,
        "trigger_model": None, "trigger_base_url": None, "trigger_cache": None, "localize_topk": None,
        "localize_strategy": None, "localize_dirs": None, "localize_rerank": None, "oh_native_tool_calling": None,
        "given_files": False, "mode": "autonomous", "model": args.model, "base_url": args.base_url,
        "max_steps": args.max_steps, "max_tokens": args.max_tokens, "temperature": temperature,
        "reasoning": c["reasoning"], "sampling_preset": preset, "sample_size": -1,
        "concurrency": args.tasks_parallel, "command_timeout": None, "eval_workers": args.eval_parallel,
        "eval_timeout": args.eval_timeout, "rollout_only": False, "run_id": run_id,
        "hardware": {"node": os.uname().nodename, "driver": "driver/run_taskmajor.py",
                     "backend": os.environ.get("SWEPIPE_BACKEND", "apptainer")},
        "versions": {}, "replication": {"tag": args.tag, "cell": c["cell"], "run": c["run"],
                                         "first_action": bool(c.get("first_action"))},
    }
    return {**c, "agent": agent, "run_id": run_id, "run_dir": Path(args.results_dir) / run_id, "config": config}


def cell_done(cell: dict, iid: str) -> bool:
    rec = cell["run_dir"] / "tasks" / f"{iid}.json"
    if not rec.exists() or infra_error(cell, iid):
        return False
    patch = (json.loads(rec.read_text()).get("model_patch") or "").strip()
    if not patch:
        return True  # empty patch: nothing to grade
    model_safe = cell["config"]["model"].replace("/", "__")
    return (cell["run_dir"] / "logs/run_evaluation" / cell["run_id"] / model_safe / iid / "report.json").exists() or \
        (cell["run_dir"] / "logs/run_evaluation" / cell["run_id"] / model_safe / iid / "run_instance.log").exists()


def endpoint_healthy(base_url: str) -> bool:
    import urllib.request
    req = urllib.request.Request(base_url.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY') or 'dummy'}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def wait_healthy(base_url: str) -> None:
    waited = 0
    while not endpoint_healthy(base_url):
        if waited % 300 == 0:
            log(f"[endpoint] {base_url} not answering - waiting (check the Colab tab / tunnel)")
        time.sleep(30)
        waited += 30


# Exit statuses mini records for server/transport exceptions (the model never produced an answer): infrastructure.
INFRA_EXITS = {"InternalServerError", "APIConnectionError", "ServiceUnavailableError", "APIError", "Timeout",
               "BadGatewayError", "RateLimitError"}


def infra_error(cell: dict, iid: str) -> str | None:
    """An 'error:' exit status means the run died on infrastructure (server, tunnel, container, env probe):
    the authors' 540 E4B free-form rollouts had none. Such records must be retried, never scored."""
    rec = cell["run_dir"] / "tasks" / f"{iid}.json"
    if not rec.exists():
        return None
    es = json.loads(rec.read_text()).get("exit_status") or ""
    return es if (es.startswith("error") or es in INFRA_EXITS) else None


def discard(cell: dict, iid: str) -> None:
    (cell["run_dir"] / "tasks" / f"{iid}.json").unlink(missing_ok=True)
    model_safe = cell["config"]["model"].replace("/", "__")
    shutil.rmtree(cell["run_dir"] / "logs/run_evaluation" / cell["run_id"] / model_safe / iid, ignore_errors=True)


def docker_free_gb() -> float:
    return shutil.disk_usage("/").free / 1e9


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="swebench-verified-easy")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--tag", required=True, help="phase tag in run ids, e.g. p1")
    ap.add_argument("--cells", required=True, help="name:think|nothink:def|<temp>,...")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--tasks-parallel", type=int, default=2)
    ap.add_argument("--eval-parallel", type=int, default=4, help="global cap on concurrent grading containers")
    ap.add_argument("--eval-timeout", type=int, default=600)
    ap.add_argument("--prefetch", type=int, default=2, help="images pulled ahead of the running tasks")
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    ap.add_argument("--infra-retries", type=int, default=3, help="retries for rollouts that died on infrastructure")
    ap.add_argument("--pull-tries", type=int, default=15, help="image pull tries, 2 min apart (rides out DNS outages)")
    ap.add_argument("--finalize", action="store_true",
                    help="write final metrics even if some pairs stay unfinished after retries (they are listed)")
    ap.add_argument("--only", default="", help="comma-separated instance ids (testing)")
    ap.add_argument("--keep-images", action="store_true", help="do not remove images after a task (testing)")
    ap.add_argument("--reverse", action="store_true", help="process tasks last-to-first (a second driver alongside one "
                    "running first-to-last only overlaps with it near the end)")
    ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parents[1] / "runs"))
    args = ap.parse_args()
    if os.environ.get("SWEPIPE_BACKEND") != "docker":
        raise SystemExit("set SWEPIPE_BACKEND=docker (the task-major driver uses the Docker executor)")

    instances = load_instances(args.dataset)
    if args.only:
        keep = set(args.only.split(","))
        instances = [i for i in instances if i.instance_id in keep]
    cells = [build_cell(args, c) for c in parse_cells(args.cells, args.runs)]
    log(f"{len(instances)} tasks x {len(cells)} cell-runs; results -> {args.results_dir}")

    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.utils import load_swebench_dataset
    full = load_swebench_dataset(instances[0].hf_dataset, instances[0].hf_split, [i.instance_id for i in instances])
    specs = {inst["instance_id"]: make_test_spec(inst) for inst in full}

    todo = [i for i in instances if not all(cell_done(c, i.instance_id) for c in cells)]
    if args.reverse:
        todo.reverse()
    log(f"{len(instances) - len(todo)} tasks already complete, {len(todo)} to run")

    eval_sem = threading.Semaphore(args.eval_parallel)
    pulled: dict[str, threading.Event] = {i.instance_id: threading.Event() for i in todo}
    pull_errors: dict[str, str] = {}
    slots = threading.Semaphore(args.tasks_parallel + args.prefetch)  # images on disk at once

    def puller() -> None:
        for inst in todo:
            slots.acquire()
            while docker_free_gb() < args.min_free_gb:
                log(f"[disk] {docker_free_gb():.0f} GB free < {args.min_free_gb} - waiting before pulling")
                time.sleep(60)
            t0 = time.time()
            for attempt in range(1, args.pull_tries + 1):   # each try = 3 quick pulls; then wait out the outage
                try:
                    evaluator._ensure_image(inst.instance_id)
                    log(f"[pull] {inst.instance_id} ({time.time() - t0:.0f}s, {docker_free_gb():.0f} GB free)")
                    pull_errors.pop(inst.instance_id, None)
                    break
                except Exception as exc:  # noqa: BLE001
                    pull_errors[inst.instance_id] = str(exc)[-300:]
                    log(f"[pull] try {attempt}/{args.pull_tries} failed {inst.instance_id}: {pull_errors[inst.instance_id][-160:]}")
                    if attempt < args.pull_tries:
                        time.sleep(120)
            pulled[inst.instance_id].set()

    def run_task(inst) -> str:
        iid = inst.instance_id
        pulled[iid].wait()
        try:
            if iid in pull_errors:
                return f"{iid}: pull failed"
            t0 = time.time()
            # 1) rollouts: every cell-run on this task at once (their run_pipeline, rollout phase only).
            #    Infra failures (server/tunnel/container/env probe) are discarded and retried, never scored.
            pending = list(cells)
            for attempt in range(1, args.infra_retries + 2):
                wait_healthy(args.base_url)
                with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                    futs = [pool.submit(run_pipeline, agent=c["agent"], instances=[inst], config=c["config"],
                                        run_dir=c["run_dir"], concurrency=1, skip_eval=True, console=QUIET)
                            for c in pending]
                    for f in futs:
                        f.result()
                failed = [c for c in pending if infra_error(c, iid)]
                if not failed:
                    break
                for c in failed:
                    log(f"[infra] {iid} {c['run_id'][-10:]}: {infra_error(c, iid)[:160]} (attempt {attempt})")
                    if attempt <= args.infra_retries:
                        discard(c, iid)
                pending = failed
            # 2) grading: official spec + grader through the Docker executor, absolute paths (thread-safe)
            def grade(c):
                if infra_error(c, iid):
                    return  # left ungraded and flagged; excluded by the >5% infra rule, re-runnable later
                rec = json.loads((c["run_dir"] / "tasks" / f"{iid}.json").read_text())
                pred = {"instance_id": iid, "model_name_or_path": c["config"]["model"],
                        "model_patch": rec.get("model_patch") or ""}
                with eval_sem:
                    evaluator._docker_run_instance(specs[iid], pred, c["run_id"], args.eval_timeout, base=c["run_dir"])
            with ThreadPoolExecutor(max_workers=len(cells)) as pool:
                for f in [pool.submit(grade, c) for c in cells]:
                    f.result()
            return f"{iid}: done in {time.time() - t0:.0f}s"
        finally:
            img = evaluator._docker_image(iid)
            in_use = subprocess.run(["docker", "ps", "-q", "--filter", f"ancestor={img}"], capture_output=True, text=True).stdout.strip()
            if not args.keep_images and not in_use:   # another driver may be using the same task right now
                subprocess.run(["docker", "rmi", "-f", img], capture_output=True)
            slots.release()

    threading.Thread(target=puller, daemon=True).start()
    with ThreadPoolExecutor(max_workers=args.tasks_parallel) as pool:
        futs = {pool.submit(run_task, i): i.instance_id for i in todo}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                log(f"[task {n}/{len(todo)}] {f.result()}")
            except Exception as exc:  # noqa: BLE001 — one bad task must not stop the phase
                log(f"[task {n}/{len(todo)}] ERROR {futs[f]}: {str(exc)[-300:]}")

    # 3) final pass per cell-run: their run_pipeline over all tasks -> rollouts and grades are found on disk,
    #    nothing is pulled; writes the aggregate report + metrics.json in their exact format. Grading already
    #    happened per task (incl. apply failures / timeouts, which leave no report.json), so the executor and
    #    the image check are disabled here: nothing is re-pulled or re-graded.
    missing = [(i.instance_id, c["run_id"][-8:]) for i in instances for c in cells if not cell_done(c, i.instance_id)]
    if missing:
        (Path(args.results_dir) / f"{args.tag}_unfinished.json").write_text(json.dumps(missing, indent=1))
        if not args.finalize:
            log(f"[incomplete] {len(missing)} (task, cell-run) pairs not finished (e.g. {missing[:3]}) - no final metrics "
                f"written; re-run this command to finish them (or --finalize once retries are exhausted)")
            return
        log(f"[finalize] writing final metrics with {len(missing)} unfinished pairs listed in {args.tag}_unfinished.json "
            f"(excluded pairwise in the analysis, per PREREG)")
    evaluator._docker_run_instance = lambda *a, **k: None
    evaluator._image_present = lambda iid: True
    for c in cells:
        m = run_pipeline(agent=c["agent"], instances=instances, config=c["config"], run_dir=c["run_dir"],
                         concurrency=1, eval_workers=1, eval_timeout=args.eval_timeout, console=QUIET)
        t = m["totals"]
        log(f"[final] {c['run_id']}: resolved {t['resolved']}/{t['instances']} empty {t['empty_patch']} "
            f"malformed {t['malformed']} avg_turns {t['avg_turns']:.1f}")


if __name__ == "__main__":
    main()
