"""Bounded GPU rollout fan-out; only the CPU language node receives the API key."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import sys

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


def run_job(root, job):
    from export import dump
    from rollout import episode

    path = Path("attempts") / job["key"]
    dst = root / path
    if (dst / "meta.json").is_file():
        return json.loads((dst / "meta.json").read_text())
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


@app.function(image=image, gpu="A100", cpu=2, timeout=900, max_containers=8, volumes={"/out": volume})
def worker(run_id, job):
    paths()
    volume.reload()
    result = run_job(Path("/out") / run_id, job)
    volume.commit()
    return result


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
         output: str = "", coverage: str = "", stub: bool = False, fixture: bool = False):
    sys.path[:0] = [str(HERE), str(REPO), str(ENGINE)]
    from graph import request, run
    from specs import FAILURES, examples, fixture_examples
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("run-id must be a simple name")
    if not (1 <= specs <= 30 and 1 <= seeds <= 64 and 1 <= rounds <= 10 and 1 <= budget <= 2000):
        raise ValueError("invalid run bounds")
    root = Path(output).expanduser() if output else REPO.parent / f"rc-datagen-{run_id}"
    gap = json.loads((Path(coverage) if coverage else HERE / "coverage.json").read_text())
    if fixture:
        specs, rounds = 2, 1
    initial = {"gap": gap, "n_specs": specs, "seeds": seeds, "max_rounds": rounds,
               "max_episodes": budget, "criteria": dict.fromkeys(FAILURES, 2)}

    def language(node, data):
        if fixture:
            return ({"specs": list(fixture_examples())} if node == "plan" else
                    {"stop": True, "feedback": "Fixed two-order fixture matrix completed."}), {}
        if stub:
            if node == "plan":
                return {"specs": list(examples())[:data["n_specs"]]}, {}
            return {"stop": True, "feedback": "Deterministic smoke complete."}, {}
        if not secrets:
            return request(node, data)
        return language_node.remote(node, data)

    def collect(jobs):
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda job: worker.remote(run_id, job), jobs))

    result = run(root, initial, language, collect, lambda rows, gap: publisher.remote(run_id, rows, gap),
                 run_id=run_id)
    print(json.dumps(result["report"], indent=2))
    print(f"Trace: {root / 'trace.jsonl'}; dataset/report: {VOLUME}:{run_id}")
