"""Checkpointed task planning, deterministic verification, and bounded collection."""

from collections import Counter
import functools
import hashlib
import json
import os
from pathlib import Path
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

from export import dump
from specs import SCHEMA, START_POSES, examples, obj, validate


MODEL = "gpt-4.1-mini-2025-04-14"
CRITIC = obj({"stop": {"type": "boolean"}, "feedback": {"type": "string"}})


class State(TypedDict, total=False):
    run_id: str
    gap: dict
    n_specs: int
    seeds: int
    max_rounds: int
    max_episodes: int
    round: int
    specs: list
    valid: list
    rejected: list
    attempts: list
    criteria: dict
    decision: dict
    report: dict


def request(node, data):
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        return ({"specs": list(examples())[:data["n_specs"]]} if node == "plan" else
                {"stop": data["round"] >= data["max_rounds"],
                 "feedback": "Stub: loop only as allowed by the configured budget."}), {}
    schema = SCHEMA if node == "plan" else CRITIC
    system = (
        "Design public-kit training scenes, never infer actual hidden tasks. Return n_specs scenes. "
        "Use 1–2 goals and up to two distractors; unique part SKUs and IDs. Each part uses one of the "
        "engine poses listed in allowed_spawn_poses. Aim for "
        "two different failure types per spec, all four allowed rooms, "
        "jitter_m 0.008 and yaw_jitter_deg 15. Use only matching bore for a bolt and matching hex "
        "pocket for a nut, or tray. Use wrong_part only with a distractor, and seat_offset or "
        "insertion_stall only when the first goal is a fixture. Each goals[].part must exactly equal a parts[].id, not its kit; "
        "use IDs like target, first, second, and decoy. For EVERY spec include 2–6 different full "
        "instructions, each covering ALL goals and no distractors. For an ordered pair each "
        "paraphrase must include the same explicit order. Select by kind or M size, not colour. "
        "Use instructions like 'Put the M24 nut in the tray.' / 'Place the M24 nut into the tray.' "
        "For ordered pairs use 'Put ... in ..., then place ... in ...'. For unordered use and. "
        "Prioritize gaps: washer/nut to tray, less-covered sizes, nut-first, decoy selection, and "
        "routes that are different from seen task families. Part list order determines 4 safe pads. "
        "Do not propose any physics or safety changes."
        if node == "plan" else
        "Review verified robot simulation outcomes from a limited budget. Decide to stop if the "
        "coverage targets or budget are met, or give concise next-round adjustments prioritizing "
        "unfilled goals and failure modes with measurable recovery. Do not lower safety limits."
    )
    if node == "plan":
        data = {**data, "allowed_spawn_poses": START_POSES,
                "valid_examples": [s for i, s in enumerate(examples()) if i in (0, 4, 7)]}
    response = OpenAI(timeout=120, max_retries=1).responses.create(
        model=MODEL, instructions=system, input=json.dumps(data), max_output_tokens=6500 if node == "plan" else 500,
        text={"format": {"type": "json_schema", "name": node, "schema": schema, "strict": True}},
    )
    usage = response.usage
    tokens = (usage.input_tokens, usage.output_tokens) if usage else (0, 0)
    return json.loads(response.output_text), {"model": MODEL, "input_tokens": tokens[0],
        "output_tokens": tokens[1], "estimated_usd": round((tokens[0] * .40 + tokens[1] * 1.60) / 1e6, 6)}


def family(spec):
    kits = {p["id"]: p["kit"] for p in spec["parts"]}
    goals = tuple((kits[g["part"]], g["seat"]) for g in spec["goals"])
    return repr((goals if spec["ordered"] else tuple(sorted(goals)), spec["ordered"]))


def known_attempts(state):
    return [dict({k: r[k] for k in ("family", "failure", "kept", "reason", "split")},
                 spec=r["spec"]["id"]) for r in state.get("attempts", [])]


def round_stats(state):
    attempts = state.get("attempts", [])
    kept = [r for r in attempts if r["kept"]]
    return {
        "attempted_by_spec": dict(Counter(r["spec"]["id"] for r in attempts)),
        "kept_by_spec": dict(Counter(r["spec"]["id"] for r in kept)),
        "unrecovered_by_failure": dict(Counter(r["failure"] for r in attempts if not r["kept"])),
        "coverage": {k: dict(Counter(v for r in kept for v in values(r))) for k, values in (
            ("family", lambda r: [r["family"]]),
            ("failure", lambda r: [r["failure"]]),
            ("seat", lambda r: [g["seat"] for g in r["spec"]["goals"]]),
            ("kit", lambda r: [p["kit"] for p in r["spec"]["parts"]]),
        )},
    }


def jobs_for(state):
    jobs = []
    groups = sorted({family(spec) for spec in state["valid"]})
    previous = {r["family"]: r["split"] for r in state.get("attempts", [])}
    new_groups = [g for g in groups if g not in previous]
    for i, group in enumerate(new_groups):
        previous[group] = "heldout" if len(new_groups) > 1 and i % 5 == 0 else "train"
    for j, spec in enumerate(state["valid"]):
        group = family(spec)
        split = previous[group]
        for i in range(state["seeds"]):
            seed = 30_000 + 2 * (state["round"] * 10_000 + j * state["seeds"] + i) + (split == "heldout")
            for failure in spec["failures"]:
                key = hashlib.sha256(json.dumps([spec, seed, failure], sort_keys=True).encode()).hexdigest()[:20]
                jobs.append({"spec": spec, "family": group, "split": split, "seed": seed, "failure": failure,
                             "key": key})
    return jobs[:max(0, state["max_episodes"] - len(state.get("attempts", [])))]


def build(checkpoint, root, language, run_jobs, publish):
    def trace(fn):
        @functools.wraps(fn)
        def wrapped(state):
            started = time.monotonic()
            record = {"node": fn.__name__, "timestamp": time.time(), "round": state.get("round", 0),
                      "input": {**state, "attempts": known_attempts(state)}}
            try:
                result, usage = fn(state)
                record.update(output=result, usage=usage)
                return result
            except Exception as error:
                record["error_type"] = type(error).__name__
                raise
            finally:
                record["latency_s"] = round(time.monotonic() - started, 3)
                with (root / "trace.jsonl").open("a") as f:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
        return wrapped

    @trace
    def plan(state):
        data = {k: state[k] for k in ("n_specs", "gap")}
        data.update(past=known_attempts(state), feedback=state.get("decision", {}),
                    rejected=state.get("rejected", []), stats=round_stats(state))
        proposal, usage = language("plan", data)
        return {"specs": proposal["specs"][:state["n_specs"]], "round": state.get("round", 0) + 1}, usage

    @trace
    def verify(state):
        good, bad, ids = [], [], set()
        for spec in state["specs"]:
            try:
                validate(spec)
                if spec["id"] in ids:
                    raise ValueError("duplicate spec id in batch")
                good.append(spec)
                ids.add(spec["id"])
            except Exception as error:
                bad.append({"spec": spec.get("id", "unknown") if isinstance(spec, dict) else "unknown",
                            "reason": str(error).split("\n", 1)[0]})
        return {"valid": good, "rejected": bad}, {}

    @trace
    def rollout(state):
        return {"attempts": [*state.get("attempts", []), *run_jobs(jobs_for(state))]}, {}

    @trace
    def critique(state):
        counts = dict(Counter(r["failure"] for r in state["attempts"] if r["kept"]))
        data = {"round": state["round"], "max_rounds": state["max_rounds"],
                "remaining": state["max_episodes"] - len(state["attempts"]),
                "kept_by_recovery": counts, "attempts": known_attempts(state),
                "gap": state["gap"]["gaps"], "rejected": state["rejected"],
                "criteria": state["criteria"], "stats": round_stats(state)}
        decision, usage = language("critique", data)
        goals_met = all(counts.get(k, 0) >= n for k, n in state["criteria"].items())
        decision["stop"] = bool(decision["stop"] or goals_met or
                                state["round"] >= state["max_rounds"] or data["remaining"] <= 0)
        return {"decision": decision}, usage

    @trace
    def finish(state):
        return {"report": publish(state["attempts"], state["gap"])}, {}

    graph = StateGraph(State)
    for name, node in (("plan", plan), ("validate", verify), ("rollout", rollout),
                       ("critique", critique), ("export", finish)):
        graph.add_node(name, node)
    for a, b in ((START, "plan"), ("plan", "validate"), ("validate", "rollout"),
                 ("rollout", "critique"), ("export", END)):
        graph.add_edge(a, b)
    graph.add_conditional_edges("critique",
        lambda state: "export" if state["decision"]["stop"] else "plan",
        {"export": "export", "plan": "plan"})
    return graph.compile(checkpointer=checkpoint)


def run(root, initial, language, collect, publish, *, run_id):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if os.environ.get("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
    with SqliteSaver.from_conn_string(str(root / "graph.sqlite")) as checkpointer:
        graph = build(checkpointer, root, language, collect, publish)
        config = {"configurable": {"thread_id": "datagen"}, "recursion_limit": 5 * initial["max_rounds"] + 5}
        snapshot = graph.get_state(config)
        if snapshot.values and snapshot.values.get("run_id") != run_id:
            raise ValueError("output directory belongs to another or unidentified run; choose a new directory")
        result = (graph.invoke({**initial, "run_id": run_id}, config) if not snapshot.values else
                  graph.invoke(None, config) if snapshot.next else snapshot.values)
    dump(root / "result.json", result)
    return result
