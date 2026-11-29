# Recovery demonstration data generation

Use the official public MuJoCo assets to add coverage and corrective demonstrations to a π0.5 behavior-cloning mix. This is **imitation learning**, not reinforcement learning: the analytical teacher supplies the corrective actions; no learner updates a policy from a reward. There is no effect on the judged policy.

## Workflow

1. **Audit** the pinned 93 real, 20 M1 sim, and 38 fixture sim episodes. `coverage.json` reports observed part/size/seat/order/instruction/room/light/outcome/recovery counts. Real sizes and recoveries aren't annotated; unknown is not zero. All 58 retained source sim episodes have `recovery: false`, and all 38 fixture demos go bolt-first.
2. **Plan → validate → roll out → critique → export** with LangGraph. OpenAI proposes specs and paraphrases and reviews observed outcomes. It does not control the arm or set safety limits. Pure-Python validation checks schema, kit, fixture compatibility, engine spawn geometry, and unique round-trip instruction grounding; rechecks grounding after the engine draws and settles each seeded scene. The public variation profile controls cameras, lighting, fixture, and permitted clutter. Do not use private task names, assets, or content.
3. **Record** simulation with a privileged geometric teacher (same placement primitives and joint planner as the analytical submission, but simulator pose feedback, no learned detector). Inject a biased grasp, loosened grip or release, deliberate pre-insertion misalignment, a wrong distractor pickup, external shove, or biased perceived location. Require a measured failure marker and scorer-confirmed recovery; keep no stop/clamp/nonfinite episode. Setup, arm-origin/flange protection, and measured force/momentum/power checks use the published envelope. An offset is intentionally aborted and retried from above, not forced farther into contact.
4. **Export** LeRobot v3 directory trees `datasets/train` and `datasets/heldout`, with 20 Hz, left/right/wrist 640×360 H.264, six joints + opening, next **measured** absolute joints + commanded gripper, velocity, timestamps and task metadata. The held-out set reserves goal families and seeds; it is not hidden-task evaluation. Prefer assessing on unseen public-profile scenes and real video too.
5. Review `report.md` (per-spec acceptance/coverage and frame sheets), `summary.json`, and the raw attempts. A kept episode is still not an endorsement of an injection's bad commands. Sidecars record `events`, `phase`, and per-frame `learn`. Stock loaders ignore the mask. Use the exported training index as shown below to exclude any chunk that overlaps a masked action or needs action padding. Retain unperturbed successful demos as the majority of data and compare with a baseline.

The existing Kaedim/Project Sim kit meshes and rooms are already in the public bundle; generating substitute fasteners is unnecessary and risks changing dimensions or fit. Use Kaedim assets only where the organizers permit it (e.g. background variation), with attribution; do not replace competition collision meshes. Re-export footage through the official simulation cameras and compare with labeled real examples.

## Run

Use Python 3.11 or later, Modal credentials, the official public practice engine (archive with `PUBLISHED_FROM` = `f864e36a1fd1d948222db176a43043a7e3b8db03`, the engine used here), and optionally `OPENAI_API_KEY` in the environment. The API key is passed as a Modal Secret only to the CPU language function. With no key, or `--stub`, the flow uses example specs and a deterministic critic. Do not place credentials in repo files. If `LANGSMITH_API_KEY` is present, LangGraph tracing is enabled; inputs and outputs contain public dataset summaries and generated specs. Each node also appends to local `trace.jsonl` with inputs, outputs, latency and model token/cost estimates.

Run from the Git repository root:

```sh
python3.11 -m venv .venv-datagen
source .venv-datagen/bin/activate
python -m pip install -r training-ideas/datagen/requirements.txt
export RC_ENGINE_ROOT=/path/to/reality-check-practice/engine
export PYTHONPATH="training-ideas/datagen:$RC_ENGINE_ROOT"

python training-ideas/datagen/audit.py /path/to/work/coverage.json
python -m unittest discover -s training-ideas/datagen -p 'test_*.py'
python -m modal run training-ideas/datagen/modal_app.py \
  --run-id smoke --specs 10 --seeds 2 --rounds 1 --budget 40
python -m modal volume get rc-recovery-datagen smoke /path/to/work/
```

Resume by repeating the same command with the same run ID and output directory. The local SQLite checkpoint saves node state, and each attempt is cached by spec, seed and injection on the Modal volume. Use a new run ID and output directory for any code, budget, goal, or teacher change. Checkpoints without an identifiable run ID require the original code revision to resume. Raise `--rounds` to request iterative adjustments and set `--budget` to cap total attempted rollouts; proposal and critic refusals never bypass validation. Workers use A100/EGL, at most eight concurrently by default.

For a time-bounded run, set `--rollout-deadline` to a Unix timestamp in seconds. The app stops dispatching new rollouts at that cutoff, collects work already in flight, and exports the partial dataset. Leave time after the cutoff for in-flight rollouts, export and any upload. With a deadline the app uses at most ten A100 containers. The optional `--parallel-rollouts` mode runs up to three isolated simulator processes per A100. Use `--target-kept` to stop after the first completed planning round that reaches the target, subject to the attempt budget, round cap and rollout cutoff.

For a deterministic fixture check rather than OpenAI-generated proposals:

```sh
python -m modal run training-ideas/datagen/modal_app.py \
  --run-id fixture-smoke --fixture --seeds 2 --budget 12
```

The matrix exercises bolt-first and nut-first orders with a transport drop, an XY/yaw offset at clearance, and a misaligned descent that stops at the fixture rim. A stall only counts after contact is observed while the part is above its seated height. The teacher must then lift, realign, and achieve the full scored sequence.

### Load recovery chunks for training

Each frame pairs the measured, pre-step joint position and gripper opening in `observation.state` with the
absolute joint target and gripper command sent for that step in `action`. Earlier measured-state action
labels cannot be re-exported by this version. Regenerate those rollouts under a new run ID.

`training_index.json` stores the clean action ranges per episode in the local shard. Use the checkpoint's **training** action offsets, not the number of actions executed per inference call. For example, the [pinned π0.5 checkpoint](https://huggingface.co/Sahana16/rc-qwen-pi0-weights/blob/08c0ab1ea8151d30c0045a68b1b7b3c88f6a9bca/pi05/config.json) predicts 16 actions; the policy YAML executes only 8.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import Subset
from training_index import chunk_indices

root = Path("datasets/train")
offsets = range(16)  # use the checkpoint config's action_delta_indices
raw = LeRobotDataset("local/recovery", root=root,
                     delta_timestamps={"action": [i / 20 for i in offsets]})
clean_training_data = Subset(raw, chunk_indices(root, offsets))
```

Construct this subset over the full local shard, before shuffling, merging shards, or filtering episodes. For the π0.5 policy, map left/wrist/right to `base_0_rgb`/`left_wrist_0_rgb`/`right_wrist_0_rgb`, as in its actor config. If fitting new normalization statistics, fit them on clean labels rather than the raw export stats.

### Cost model

GPT-4.1 mini: about **$0.40 per million input tokens and $1.60 per million output tokens**, plus any applicable charges/tier differences. For 6k total input and 4k total output per plan+critique, budget about **$0.009/round**; sum actual estimates in the trace. GPU: at an illustrative **$2.10/hour A100** rate, 40 × 60 GPU-seconds is **$1.40** before CPU, cold starts, storage and transfer. Use attempted seconds, not just kept seconds, and your Modal rate card for real estimates. Parallelism reduces elapsed time, not aggregate GPU billing.
