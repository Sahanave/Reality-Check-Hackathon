"""Bounded GPU rollout fan-out; only the CPU language node receives the API key."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import sys
import time

import modal


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ENGINE = Path(os.environ.get("RC_ENGINE_ROOT", REPO.parent / "rc-modal-rehearsal/reality-check-practice/engine"))
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOLUME = "rc-recovery-datagen"
app = modal.App("rc-recovery-datagen")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = (modal.Image.from_registry(IMAGE).entrypoint([])
         .apt_install("ffmpeg", "libegl1")
         .pip_install("mujoco==4.0.1", "pyarrow==23.0.1", "jsonschema==4.25.1",
                      "langgraph==1.0.5", "langgraph-checkpoint-sqlite==3.0.1",
                      "langsmith==0.5.1", "openai==2.14.0")
         .env({"MUJOCO_GL": "egl", "OPENBLAS_NUM_THREADS": "1",
               "PYTHONPATH": "/opt/datagen:/opt/policy:/opt/engine"})
         .add_local_dir(ENGINE / "rc_engine", "/opt/engine/rc_engine")
         .add_local_dir(REPO / "perception", "/opt/policy/perception")
         .add_local_dir(REPO / "synth", "/opt/policy/synth")
         .add_local_dir(HERE, "/opt/datagen"))
secrets = [modal.Secret.from_dict({"OPENAI_API_KEY": os.environ["OPENAI_API_KEY"]})] if os.environ.get("OPENAI_API_KEY") else []


def paths():
    for directory in ("/opt/datagen", "/opt/policy", "/opt/engine"):
        if directory not in sys.path:
            sys.path.insert(0, directory)


def cached_job(root, job):
    meta = root / "attempts" / job["key"] / "meta.json"
    return json.loads(meta.read_text()) if meta.is_file() else None


def run_job(root, job):
    cached = cached_job(root, job)
    if cached is not None:
        return cached
    from export import dump
    from rollout import episode

    path = Path("attempts") / job["key"]
    dst = root / path
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    result, rows = episode(job["spec"], job["seed"], job["failure"], dst)
    result.update({k: job[k] for k in ("family", "split", "key")}, path=str(path))
    if result["kept"]:
        dump(dst / "rows.json", rows)
    else:
        for mp4 in dst.glob("*.mp4"):
            mp4.unlink()
    dump(dst / "meta.json", result)
    return json.loads((dst / "meta.json").read_text())


@app.function(image=image, gpu="A100", cpu=2, timeout=900, max_containers=10, volumes={"/out": volume})
def worker(run_id, job):
    paths()
    volume.reload()
    result = run_job(Path("/out") / run_id, job)
    volume.commit()
    return result


def run_batch_job(args):
    paths()
    root, deadline, job = args
    return run_job(root, job) if time.time() < deadline else None


@app.function(image=image, gpu="A100", cpu=6, timeout=180, max_containers=10, volumes={"/out": volume})
def batch_worker(run_id, jobs, deadline):
    volume.reload()
    root = Path("/out") / run_id
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(run_batch_job, ((root, deadline, job) for job in jobs)))
    volume.commit()
    return [row for row in results if row is not None]


@app.function(image=image, cpu=1, timeout=150, volumes={"/out": volume})
def load_cached(run_id, jobs):
    volume.reload()
    root = Path("/out") / run_id
    return [row for job in jobs if (row := cached_job(root, job)) is not None]


def collect_jobs(run_id, jobs, rollout_deadline, parallel_rollouts):
    def before_deadline():
        return not rollout_deadline or time.time() < rollout_deadline

    def collect_batch(batch):
        return batch_worker.remote(run_id, batch, rollout_deadline) if before_deadline() else []

    def collect_one(job):
        return worker.remote(run_id, job) if before_deadline() else None

    rows = []
    if before_deadline():
        with ThreadPoolExecutor(max_workers=10 if rollout_deadline else 8) as pool:
            if parallel_rollouts:
                batches = [jobs[i:i+6] for i in range(0, len(jobs), 6)]
                rows = [row for batch in pool.map(collect_batch, batches) for row in batch]
            else:
                rows = [row for row in pool.map(collect_one, jobs) if row is not None]
    if not before_deadline():
        by_key = {row["key"]: row for row in rows}
        missing = [job for job in jobs if job["key"] not in by_key]
        if missing:
            by_key.update((row["key"], row) for row in load_cached.remote(run_id, missing))
        rows = [by_key[job["key"]] for job in jobs if job["key"] in by_key]
    return rows


@app.function(image=image, cpu=1, timeout=150, secrets=secrets)
def language_node(node, data):
    paths()
    from graph import request
    return request(node, data)


@app.function(image=image, cpu=2, timeout=900, volumes={"/out": volume})
def publisher(run_id, rows, gap):
    paths()
    from export import export
    volume.reload()
    result = export(Path("/out") / run_id, rows, gap)
    volume.commit()
    return result


@app.local_entrypoint()
def main(run_id: str, specs: int = 10, seeds: int = 2, rounds: int = 1, budget: int = 40,
         output: str = "", coverage: str = "", stub: bool = False, fixture: bool = False,
         rollout_deadline: int = 0, target_kept: int = 0, parallel_rollouts: bool = False):
    sys.path[:0] = [str(HERE), str(REPO), str(ENGINE)]
    from graph import request, run
    from specs import FAILURES, examples, fixture_examples
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("run-id must be a simple name")
    if not (1 <= specs <= 30 and 1 <= seeds <= 64 and 1 <= rounds <= 10 and 1 <= budget <= 4000
            and 0 <= target_kept <= budget):
        raise ValueError("invalid run bounds")
    if parallel_rollouts and not rollout_deadline:
        raise ValueError("parallel rollouts require a rollout deadline")
    root = Path(output).expanduser() if output else REPO.parent / f"rc-datagen-{run_id}"
    gap = json.loads((Path(coverage) if coverage else HERE / "coverage.json").read_text())
    if fixture:
        specs, rounds = 2, 1
    initial = {"gap": gap, "n_specs": specs, "seeds": seeds, "max_rounds": rounds,
               "max_episodes": budget, "criteria": dict.fromkeys(FAILURES, target_kept or 2)}

    def language(node, data):
        if rollout_deadline and time.time() >= rollout_deadline:
            return ({"specs": []} if node == "plan" else
                    {"stop": True, "feedback": "Rollout deadline reached; exporting completed attempts."}), {}
        if fixture:
            return ({"specs": list(fixture_examples())} if node == "plan" else
                    {"stop": True, "feedback": "Fixed two-order fixture matrix completed."}), {}
        if stub:
            if node == "plan":
                return {"specs": list(examples())[:data["n_specs"]]}, {}
            return {"stop": True, "feedback": "Deterministic smoke complete."}, {}
        if target_kept:
            data = {**data, "target_kept": target_kept,
                    "coverage_priority": (
                        "Across rounds cover all allowed kit sizes, tray and every matching bore/hex, "
                        "bolt-first and nut-first ordered fixture pairs, and all failure types. "
                        "Use past coverage to fill gaps; do not stop before target_kept unless budget is exhausted."
                    )}
        response, usage = request(node, data) if not secrets else language_node.remote(node, data)
        if node == "critique" and target_kept:
            response["stop"] = (sum(data["kept_by_recovery"].values()) >= target_kept or
                                bool(rollout_deadline and time.time() >= rollout_deadline))
        return response, usage

    def collect(jobs):
        if not jobs:
            return []
        if rollout_deadline:
            jobs.sort(key=lambda job: (job["seed"] // 2) % seeds)
        return collect_jobs(run_id, jobs, rollout_deadline, parallel_rollouts)

    result = run(root, initial, language, collect, lambda rows, gap: publisher.remote(run_id, rows, gap),
                 run_id=run_id)
    print(json.dumps(result["report"], indent=2))
    print(f"Trace: {root / 'trace.jsonl'}; dataset/report: {VOLUME}:{run_id}")
