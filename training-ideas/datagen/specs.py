"""Bounded task proposals for public-kit simulation, not inferred hidden tasks."""

import math
import re
from collections import Counter

from perception.geometry import PARTS
from perception.grounding import ground_spec
from perception.instructions import parse_rules
from rc_engine.tasks.tabletop import START_POSES, TableTask


FAILURES = ("grasp_offset", "slip", "drop", "seat_offset", "insertion_stall", "wrong_part", "push", "perception_noise")
PADS = ((.70, -.15), (.70, -.34), (.87, -.07), (.88, -.31))
ROOMS = ("workshop", "office", "industrial_bay", "real_cell")


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def enum(items):
    return {"type": "string", "enum": list(items)}


TEXT = {"type": "string"}
SCHEMA = obj({"specs": {"type": "array", "items": obj({
    "id": TEXT,
    "parts": {"type": "array", "items": obj({"id": TEXT, "kit": enum(sorted(PARTS)),
                                           "pose": enum(sorted({pose for poses in START_POSES.values()
                                                                for pose in poses}))})},
    "goals": {"type": "array", "items": obj({"part": TEXT, "seat": enum(("tray",
              "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"))})},
    "ordered": {"type": "boolean"},
    "instructions": {"type": "array", "items": TEXT},
    "rooms": {"type": "array", "items": enum(ROOMS)},
    "jitter_m": {"type": "number"},
    "yaw_jitter_deg": {"type": "number"},
    "failures": {"type": "array", "items": enum(FAILURES)},
})}})


class Scene:
    def __init__(self, task, env=None):
        self.scene = {"fixture": (task.seats["tray"].pose.x, task.seats["tray"].pose.y)
                      if env is None else (env.fixture_pose.x, env.fixture_pose.y)}
        self.centres = {p.part.part_id: (p.spawn.xy if env is None else env.part_pose(p.name)[0])
                        for p in task.parts}
        self.seats = task.seats if env is None else env.seats

    def get(self, part):
        return {"centre": self.centres[part]} if part in self.centres else None

    def get_seat(self, seat):
        return {"centre": self.seats[seat].xy}


def check_instructions(task, instructions, env=None):
    scene = Scene(task, env)
    expected = [(task.part(goal.part).part.part_id, goal.seat) for goal in task.goals]
    for text in instructions:
        spec = parse_rules(text)
        if spec is None:
            raise ValueError(f"not recognized by the deployed parser: {text}")
        grounded = ground_spec(spec, scene, require_unique=True)
        if not grounded:
            raise ValueError(f"instruction does not uniquely ground: {text}")
        _, _, placements, ordered = grounded
        actual = [(p.part, p.seat) for p in placements]
        if ordered != task.ordered or (actual != expected if ordered else Counter(actual) != Counter(expected)):
            raise ValueError(f"wrong goals or order: {text}")


def validate(spec):
    from jsonschema import validate as schema_validate

    schema_validate({"specs": [spec]}, SCHEMA)
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", spec["id"]):
        raise ValueError("invalid task id")
    parts, goals = spec["parts"], spec["goals"]
    if not 1 <= len(parts) <= 4 or not 1 <= len(goals) <= 2 or len(parts) - len(goals) > 2:
        raise ValueError("need 1–2 goals and at most 2 distractors")
    if len({p["kit"] for p in parts}) != len(parts):
        raise ValueError("teacher tracks one instance per kit SKU")
    for field, lo, hi in (("instructions", 2, 6), ("rooms", 1, 4), ("failures", 1, 3)):
        values = spec[field]
        if not lo <= len(values) <= hi or len(set(values)) != len(values):
            raise ValueError(f"{field} must contain {lo}–{hi} distinct entries")
    if any(not .0 <= spec[k] <= limit or not math.isfinite(spec[k])
           for k, limit in (("jitter_m", .02), ("yaw_jitter_deg", 25))):
        raise ValueError("spawn variation exceeds datagen bounds")
    if "wrong_part" in spec["failures"] and len(goals) == len(parts):
        raise ValueError("wrong_part requires a distractor")
    if {"seat_offset", "insertion_stall"} & set(spec["failures"]) and goals[0]["seat"] == "tray":
        raise ValueError("insertion failures require a fixture as first goal")
    if any(len(t) > 300 or re.search(r"\b(red|blue|green|grey|gray|plastic|metal)\b", t, re.I)
           for t in spec["instructions"]):
        raise ValueError("instructions may not select by colour/material")
    kit = {p["id"]: p["kit"] for p in parts}
    for goal in goals:
        sku = kit.get(goal["part"], "")
        kind, _, size = sku.partition("_")
        matching = {"bolt": "bore_", "nut": "hex_"}.get(kind)
        if not sku or (goal["seat"] != "tray" and
                       (not matching or goal["seat"] != matching + size.split("x")[0])):
            raise ValueError("goals must use the tray or the part's matching seat")
    return make_task(spec)


def make_task(spec, phrase=0):
    goals = spec["goals"]
    targets = {goal["part"] for goal in goals}
    task = TableTask.from_json({
        "task_id": "datagen_" + spec["id"], "visibility": "public",
        "instruction": spec["instructions"][phrase], "ordered": spec["ordered"],
        "parts": [{"id": p["id"], "part": p["kit"], "spawn": {
            "xy": xy, "pose": p["pose"], "jitter": [spec["jitter_m"]] * 2,
            "yaw_jitter_deg": spec["yaw_jitter_deg"]}} for p, xy in zip(spec["parts"], PADS)],
        "goals": goals,
        "decoys": [{"part": p["id"], "not_in": sorted({g["seat"] for g in goals})}
                   for p in spec["parts"] if p["id"] not in targets],
    })
    check_instructions(task, spec["instructions"])
    return task


def examples():
    rows = [
        ("washer_tray", "washer_m33", "tray", ("push", "drop")),
        ("nut24_tray", "nut_m24", "tray", ("grasp_offset", "drop")),
        ("nut30_tray", "nut_m30", "tray", ("push", "perception_noise")),
        ("nut36_tray", "nut_m36", "tray", ("slip", "drop")),
        ("bolt16_tray", "bolt_m16x50", "tray", ("push", "wrong_part")),
        ("bolt24_tray", "bolt_m24x70", "tray", ("grasp_offset", "slip")),
        ("bolt30_tray", "bolt_m30x100", "tray", ("push", "drop")),
        ("nut24_hex", "nut_m24", "hex_m24", ("seat_offset", "grasp_offset")),
        ("nut36_hex", "nut_m36", "hex_m36", ("seat_offset", "push")),
        ("bolt16_bore", "bolt_m16x50", "bore_m16", ("seat_offset", "drop")),
    ]
    for id_, sku, seat, failures in rows:
        kind, size = sku.split("_")
        name = f"{size.split('x')[0].upper()} {kind}"
        destination = {"tray": "the tray", "hex": "its matching hex pocket",
                       "bore": "its matching hole"}[seat.split("_")[0]]
        yield {"id": id_, "parts": [{"id": "target", "kit": sku, "pose": "lying"}] +
               ([{"id": "decoy", "kit": "bolt_m24x70", "pose": "lying"}]
                if "wrong_part" in failures else []),
               "goals": [{"part": "target", "seat": seat}], "ordered": False,
               "instructions": [f"Put the {name} into {destination}.",
                                f"Place the {name} in {destination}."],
               "rooms": list(ROOMS), "jitter_m": .008, "yaw_jitter_deg": 15,
               "failures": list(failures)}


def fixture_examples():
    selections = (
        ("bolt", "bolt_m16x50", "bore_m16", "M16 bolt", "its matching hole"),
        ("nut", "nut_m30", "hex_m30", "M30 nut", "its matching hex pocket"),
    )
    parts = [{"id": name, "kit": kit, "pose": "lying"} for name, kit, *_ in selections]
    for pair in (selections, selections[::-1]):
        a, b = pair
        yield {"id": f"fixture_{a[0]}_first", "parts": parts,
               "goals": [{"part": name, "seat": seat} for name, _, seat, *_ in pair],
               "ordered": True,
               "instructions": [f"Put the {a[3]} into {a[4]}, then place the {b[3]} in {b[4]}.",
                                f"Place the {a[3]} in {a[4]} first, then put the {b[3]} in {b[4]}."],
               "rooms": list(ROOMS), "jitter_m": .008, "yaw_jitter_deg": 15,
               "failures": ["seat_offset", "insertion_stall", "drop"]}
