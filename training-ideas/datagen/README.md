# Recovery demonstration data generation

Use the official public MuJoCo assets to add coverage and corrective demonstrations to a π0.5 behavior-cloning mix. This is **imitation learning**, not reinforcement learning: the analytical teacher supplies the corrective actions; no learner updates a policy from a reward. There is no effect on the judged policy.

## Workflow

1. **Audit** the pinned 93 real, 20 M1 sim, and 38 fixture sim episodes. `coverage.json` reports observed part/size/seat/order/instruction/room/light/outcome/recovery counts. Real sizes and recoveries aren't annotated; unknown is not zero. All 58 retained source sim episodes have `recovery: false`, and all 38 fixture demos go bolt-first.
2. **Plan → validate → roll out → critique → export** with LangGraph. OpenAI proposes specs and paraphrases and reviews observed outcomes. It does not control the arm or set safety limits. Pure-Python validation checks schema, kit, fixture compatibility, engine spawn geometry, and unique round-trip instruction grounding; rechecks grounding after the engine draws and settles each seeded scene. The public variation profile controls cameras, lighting, fixture, and permitted clutter. Do not use private task names, assets, or content.
3. **Record** simulation with a privileged geometric teacher (same placement primitives and joint planner as the analytical submission, but simulator pose feedback, no learned detector). Inject a biased grasp, loosened grip or release, deliberate pre-insertion misalignment, a wrong distractor pickup, external shove, or biased perceived location. Require a measured failure marker and scorer-confirmed recovery; keep no stop/clamp/nonfinite episode. Setup, arm-origin/flange protection, and measured force/momentum/power checks use the published envelope. An offset is intentionally aborted and retried from above, not forced farther into contact.
4. **Export** LeRobot v3 directory trees `datasets/train` and `datasets/heldout`, with 20 Hz, left/right/wrist 640×360 H.264, six joints + opening, next **measured** absolute joints + commanded gripper, velocity, timestamps and task metadata. The held-out set reserves goal families and seeds; it is not hidden-task evaluation. Prefer assessing on unseen public-profile scenes and real video too.
5. Review `report.md` (per-spec acceptance/coverage and frame sheets), `summary.json`, and the raw attempts. A kept episode is still not an endorsement of an injection's bad commands. Sidecars record `events`, `phase`, and per-frame `learn`; **mask affected action rows and any π0.5 training chunk overlapping them**. Stock loaders ignore sidecar masks. Don't mix complete recovery files into unmodified behavior cloning; wire the mask into the training sampler first. Retain unperturbed successful demos as the majority of data and compare with a baseline.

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

Resume by repeating the same command with the same run ID and output directory. The local SQLite checkpoint saves node state, and each attempt is cached by spec, seed and injection on the Modal volume. Change the run ID for any code, budget, goal, or teacher change. Raise `--rounds` to request iterative adjustments and set `--budget` to cap total attempted rollouts; proposal and critic refusals never bypass validation. Workers use A100/EGL, at most eight concurrently.

### Cost model

GPT-4.1 mini: about **$0.40 per million input tokens and $1.60 per million output tokens**, plus any applicable charges/tier differences. For 6k total input and 4k total output per plan+critique, budget about **$0.009/round**; sum actual estimates in the trace. GPU: at an illustrative **$2.10/hour A100** rate, 40 × 60 GPU-seconds is **$1.40** before CPU, cold starts, storage and transfer. Use attempted seconds, not just kept seconds, and your Modal rate card for real estimates. Parallelism reduces elapsed time, not aggregate GPU billing.
