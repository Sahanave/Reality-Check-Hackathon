"""Canonical placement sentences and a bounded list for instruction matching."""

from collections import Counter
from functools import lru_cache
from itertools import product
import re

from .instructions import DESTINATIONS, KINDS, LABEL_SEMANTICS, PARTS, PICKS, SIZES, Goal, GoalSpec, parse_rules


NUMBER_PROMPT = (
    "Match the user's tabletop instruction to exactly one numbered sentence. "
    "Match every part, its destination, explicit M size, size comparison and distance landmark. "
    "A tray used as a landmark is not the destination. Keep explicit order, including A after B "
    "(B goes first). 'And' is unordered unless there is a sequence word. Do not add a size or "
    "comparison the user did not give. If no sentence is equivalent, choose 0. "
    "Return just the number, no punctuation or other text.\n" + LABEL_SEMANTICS
)
_ALIASES = {
    **dict.fromkeys(("small", "smaller", "short", "shorter", "shortest"), "smallest"),
    **dict.fromkeys(("large", "larger", "big", "bigger", "biggest", "long", "longer", "longest"), "largest"),
    **dict.fromkeys(("near", "nearer", "closer", "closest"), "nearest"),
    **dict.fromkeys(("farther", "further", "furthest"), "farthest"),
    "hole": "bore", "holes": "bore", "recess": "pocket", "pockets": "pocket",
    "bolts": "bolt", "nuts": "nut", "washers": "washer",
    "screw": "bolt", "screws": "bolt", "ring": "washer", "rings": "washer",
    "spacer": "washer", "spacers": "washer", "socket": "bore", "sockets": "bore",
    "slot": "pocket", "slots": "pocket",
}
_WORDS = set(KINDS) | {"smallest", "largest", "nearest", "farthest", "bore",
                        "pocket", "fixture", "robot", "tray"}
_SEQUENCE = r"\b(?:then|next(?! to\b)|finally|second|before|after|first)\b"
_BOUNDARY = re.compile(_SEQUENCE + r"|\band\b|[.,;]")


def _goal_key(goal):
    return goal.kind, goal.seat, goal.pick, goal.size or ""


def _spec(goals, ordered):
    return GoalSpec(tuple(goals if ordered else sorted(goals, key=_goal_key)), ordered)


def goal_sentence(goal):
    size = goal.size.upper() + " " if goal.size else ""
    rank = goal.pick + " " if goal.pick in ("smallest", "largest") else ""
    relative = ""
    if ":" in goal.pick:
        direction, landmark = goal.pick.split(":")
        prefix, _, label = landmark.partition("_")
        if label:
            landmark = f"{label.upper()} " + ("bore" if prefix == "bore" else "hex pocket")
        relative = f" {direction} {'to' if direction == 'nearest' else 'from'} the {landmark}"
    seat = {"tray": "the tray", "matching_bore": "its matching bore",
            "matching_hex": "its matching hex pocket"}[goal.seat]
    return f"put the {rank}{size}{goal.kind}{relative} in {seat}"


def canonical_sentence(spec):
    sentence = (" then " if spec.ordered else " and ").join(map(goal_sentence, spec.goals))
    return sentence[0].upper() + sentence[1:] + "."


@lru_cache(maxsize=8192)
def _features(text):
    text = re.sub(r"\bm[ -]*(\d+)(?:[×x]\d+)?\b", r"m\1", text.casefold())
    text = re.sub(r"\bnext to you\b", "nearest robot", text)
    words = [_ALIASES.get(w, w) for w in re.findall(r"\w+", text)]
    return Counter(w for w in words if w in _WORDS or re.fullmatch(r"m\d+", w))


def _distance(wanted, offered):
    return sum((3 if w in KINDS else 2) * n for w, n in (wanted - offered).items()) + sum(
        n for n in (offered - wanted).values())


class InstructionCatalog:
    def __init__(self, tasks):
        self.single_goals = tuple(
            Goal(kind, pick, size, seat)
            for kind in KINDS for seat in DESTINATIONS[kind]
            for size in (None, *sorted(SIZES[kind])) for pick in sorted(PICKS)
        )
        self.known = {}
        for task in tasks:
            for scene in task.get("variants", [task]):
                for entry in scene["instructions"]:
                    phrase = entry if isinstance(entry, str) else entry["text"]
                    parsed = parse_rules(phrase)
                    if parsed:
                        spec = _spec(parsed.goals, parsed.ordered)
                        self.known.setdefault(spec, canonical_sentence(spec))

    def candidates(self, instruction, limit=48):
        wanted = _features(instruction)
        if not any(kind in wanted for kind in KINDS):
            return ()
        pieces = [piece for piece in _BOUNDARY.split(instruction.casefold())
                  if any(kind in _features(piece) for kind in KINDS)]
        ordered = bool(re.search(_SEQUENCE, instruction, re.I))

        def ranked_goals(words, count):
            return sorted(self.single_goals,
                          key=lambda g: _distance(words, _features(goal_sentence(g))))[:count]

        pool = {_spec((g,), False) for g in ranked_goals(wanted, limit)}
        kinds = sum(wanted[k] for k in KINDS)
        pool.update(s for s in self.known if len(s.goals) == kinds)
        if 1 < len(pieces) <= len(PARTS):
            options = []
            for piece in pieces:
                words = _features(piece)
                if not words.keys() & {"pocket", "bore", "tray"} and "tray" in wanted:
                    words = words + Counter(tray=1)
                options.append((words, ranked_goals(words, 5)))
            beam = [(0, ())]
            for words, options_for_piece in options:
                beam = sorted(((cost + _distance(words, _features(goal_sentence(goal))),
                                goals + (goal,))
                               for (cost, goals), goal in product(beam, options_for_piece)),
                              key=lambda row: row[0])[:limit]
            for _, goals in beam:
                pool.add(_spec(goals, ordered))
                if ordered:
                    pool.add(_spec(goals[::-1], True))

        def rank(spec):
            sentence = self.known.get(spec) or canonical_sentence(spec)
            return (_distance(wanted, _features(sentence)) + 2 * (ordered != spec.ordered)
                    + 5 * abs(kinds - len(spec.goals)), sentence)

        return tuple((canonical_sentence(spec), spec) for spec in sorted(pool, key=rank)[:limit])

    @staticmethod
    def messages(instruction, candidates):
        choices = "\n".join(f"{i} = {sentence}" for i, (sentence, _) in enumerate(candidates, 1))
        return [{"role": "system", "content": NUMBER_PROMPT + "\n0 = none\n" + choices},
                {"role": "user", "content": instruction}]

    @staticmethod
    def decode(raw, candidates):
        raw = raw.strip()
        if not re.fullmatch(r"0|[1-9][0-9]{0,2}", raw):
            return "invalid", None
        number = int(raw)
        if not number:
            return "none", None
        if number > len(candidates):
            return "invalid", None
        return "valid", candidates[number - 1][1]
