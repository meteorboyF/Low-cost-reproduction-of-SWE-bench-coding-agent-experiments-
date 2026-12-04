"""Full ground-truth gate for the replication setup, one task image on disk at a time.

Their scripts/verify_groundtruth.py pre-stages every image before grading (~430 GB of Docker images for the 180
tasks); this does the same check task by task: pull the image, grade the GOLD patch with the same Docker executor and
official swebench spec/grader the experiments use, remove the image. Resumable; rides out DNS outages.

  SWEPIPE_BACKEND=docker external/who-should-own-the-loop/.venv/bin/python driver/run_gold_taskmajor.py
Writes runs/gold_all/{logs/...,gold_summary.json} and prints the failures.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] / "external/who-should-own-the-loop"
sys.path.insert(0, str(REPO))
from swepipe import evaluator  # noqa: E402
from swepipe.dataset import load_instances  # noqa: E402

RUN_ID = "gold-all"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="swebench-verified-easy")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "runs/gold_all"))
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--pull-tries", type=int, default=15)
    args = ap.parse_args()
    if os.environ.get("SWEPIPE_BACKEND") != "docker":
        raise SystemExit("set SWEPIPE_BACKEND=docker")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    instances = load_instances(args.dataset)
    from swebench.harness.test_spec.test_spec import make_test_spec
    from swebench.harness.utils import load_swebench_dataset
    full = load_swebench_dataset(instances[0].hf_dataset, instances[0].hf_split, [i.instance_id for i in instances])
    specs = {x["instance_id"]: make_test_spec(x) for x in full}

    def logdir(iid):
        return out / "logs/run_evaluation" / RUN_ID / "gold" / iid

    todo = [i for i in instances if not ((logdir(i.instance_id) / "report.json").exists()
                                         or (logdir(i.instance_id) / "run_instance.log").exists())]
    log(f"{len(instances)} tasks, {len(instances) - len(todo)} already graded, {len(todo)} to go")
    ready = {i.instance_id: threading.Event() for i in todo}
    failed_pull = {}
    slots = threading.Semaphore(2)   # this task + one prefetched

    def puller():
        for inst in todo:
            slots.acquire()
            for attempt in range(1, args.pull_tries + 1):
                try:
                    evaluator._ensure_image(inst.instance_id); failed_pull.pop(inst.instance_id, None); break
                except Exception as exc:  # noqa: BLE001
                    failed_pull[inst.instance_id] = str(exc)[-200:]
                    log(f"[pull] try {attempt}/{args.pull_tries} failed {inst.instance_id}")
                    if attempt < args.pull_tries:
                        time.sleep(120)
            ready[inst.instance_id].set()

    threading.Thread(target=puller, daemon=True).start()
    for n, inst in enumerate(todo, 1):
        iid = inst.instance_id
        ready[iid].wait()
        try:
            if iid in failed_pull:
                log(f"[{n}/{len(todo)}] {iid}: PULL FAILED"); continue
            t0 = time.time()
            pred = {"instance_id": iid, "model_name_or_path": "gold", "model_patch": inst.patch}
            evaluator._docker_run_instance(specs[iid], pred, RUN_ID, args.timeout, base=out)
            rep = logdir(iid) / "report.json"
            ok = rep.exists() and json.loads(rep.read_text()).get(iid, {}).get("resolved", False)
            log(f"[{n}/{len(todo)}] {iid}: {'resolved' if ok else 'NOT RESOLVED'} ({time.time() - t0:.0f}s)")
        finally:
            img = evaluator._docker_image(iid)
            if not subprocess.run(["docker", "ps", "-q", "--filter", f"ancestor={img}"], capture_output=True, text=True).stdout.strip():
                subprocess.run(["docker", "rmi", "-f", img], capture_output=True)
            slots.release()

    res = {}
    for inst in instances:
        rep = logdir(inst.instance_id) / "report.json"
        if rep.exists():
            r = json.loads(rep.read_text()).get(inst.instance_id, {})
            res[inst.instance_id] = "resolved" if r.get("resolved") else "unresolved"
        elif (logdir(inst.instance_id) / "run_instance.log").exists():
            res[inst.instance_id] = "error/apply-failed"
        else:
            res[inst.instance_id] = "not graded"
    (out / "gold_summary.json").write_text(json.dumps(res, indent=1))
    bad = {k: v for k, v in res.items() if v != "resolved"}
    log(f"[summary] gold resolved {sum(v == 'resolved' for v in res.values())}/{len(res)}; not resolved: {bad}")


if __name__ == "__main__":
    main()
