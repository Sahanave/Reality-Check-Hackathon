"""Bind text goals to detected part instances and known fixture seats."""

import numpy as np

from synth.placements import Placement

from .geometry import PARTS


def _size(part):
    return part.split("_")[1].split("x")[0]


def _destination(part, seat):
    if seat == "tray":
        return seat
    return ("bore_" if seat == "matching_bore" else "hex_") + _size(part)


def _choices(goal, poses, preferred):
    parts = [part for part in PARTS
             if part.startswith(goal.kind + "_")
             and (goal.size is None or _size(part) == goal.size)
             and poses.get(part) is not None]
    if goal.pick in ("smallest", "largest"):
        if parts:
            choose = min if goal.pick == "smallest" else max
            return [choose(parts, key=lambda part: int(_size(part)[1:]))]
    elif ":" in goal.pick and parts:
        pick, landmark = goal.pick.split(":")
        if landmark == "robot":
            target = np.zeros(2)
        elif landmark == "fixture":
            target = np.asarray(poses.scene["fixture"][:2])
        else:
            target = poses.get_seat(landmark)["centre"][:2]
        choose = min if pick == "nearest" else max
        return [choose(parts, key=lambda part: np.linalg.norm(
            np.asarray(poses.get(part)["centre"][:2]) - target))]
    return sorted(parts, key=lambda part: part not in preferred)


def _placement_plan(rows, ordered):
    names, configs, placements = {}, [], []
    for part, seat, template in rows:
        name = template.get("part", part)
        if name in names:
            name = part
        names[name] = part
        configs.append(dict(template, part=name, seat=seat))
        placements.append(Placement(name, part, seat))
    return names, configs, placements, ordered


def ground_spec(spec, poses, template=None, *, partial=False,
                require_unique=False):
    hints = []
    if template is not None:
        names = {part["id"]: part["part"] for part in template["parts"]}
        hints = [(names[goal["part"]], goal) for goal in template["goals"]]
    preferred = {part for part, _ in hints}
    choices = [_choices(goal, poses, preferred) for goal in spec.goals]

    def select(i, used_parts, used_seats, same_as=None):
        if i == len(choices):
            return None if same_as is not None else ()
        best = None
        for part in choices[i]:
            seat = _destination(part, spec.goals[i].seat)
            if part in used_parts or seat in used_seats:
                continue
            match = same_as if same_as is not None and part == same_as[i] else None
            tail = select(i + 1, used_parts | {part},
                          used_seats | ({seat} if seat != "tray" else set()), match)
            if tail is not None:
                hint = next((g for p, g in hints if p == part and g["seat"] == seat), {})
                rows = ((part, seat, hint), *tail)
                if best is None or len(rows) > len(best):
                    best = rows
                if len(rows) == len(choices) - i:
                    return rows
        if partial and not spec.ordered:
            tail = select(i + 1, used_parts, used_seats)
            if best is None or len(tail) > len(best):
                best = tail
        return best if best is not None else (() if partial else None)

    rows = select(0, set(), set())
    if rows and require_unique:
        selected = tuple(row[0] for row in rows)
        for i, (part, _, hint) in enumerate(rows):
            if hint:
                choices[i] = [part]
        if select(0, set(), set(), selected) is not None:
            return None
    return _placement_plan(rows, spec.ordered) if rows else None


def ground_template(template, poses, *, allow_missing=False):
    names = {part["id"]: part["part"] for part in template["parts"]}
    occupied = {names[goal["part"]] for goal in template["goals"]
                if poses.get(names[goal["part"]]) is not None}
    rows = []
    for goal in template["goals"]:
        part, seat = names[goal["part"]], goal["seat"]
        if poses.get(part) is None:
            kind = part.split("_")[0]
            alternatives = [other for other in PARTS if other.startswith(kind + "_")
                            and other not in occupied and poses.get(other) is not None]
            if alternatives:
                part = alternatives[0]
                if seat.startswith(("bore_", "hex_")):
                    seat = seat.split("_")[0] + "_" + _size(part)
                occupied.add(part)
            elif not allow_missing:
                return None
        rows.append((part, seat, goal))
    return _placement_plan(rows, template["ordered"])
