"""Text-only instructions expressed in the vocabulary of the placement skills."""

from dataclasses import dataclass
import json
import re

from .geometry import PARTS, SEATS


KINDS = ("bolt", "nut", "washer")
SIZES = {kind: {part.split("_")[1].split("x")[0] for part in PARTS
                if part.startswith(kind + "_")} for kind in KINDS}
DESTINATIONS = {"bolt": ("tray", "matching_bore"),
                "nut": ("tray", "matching_hex"), "washer": ("tray",)}
LANDMARKS = ("fixture", "robot", *SEATS)
PICKS = {"any", "smallest", "largest"} | {
    f"{pick}:{landmark}" for pick in ("nearest", "farthest") for landmark in LANDMARKS
}


@dataclass(frozen=True)
class Goal:
    kind: str
    pick: str
    size: str | None
    seat: str


@dataclass(frozen=True)
class GoalSpec:
    goals: tuple[Goal, ...]
    ordered: bool


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate goal spec key")
    return obj


def decode_spec(raw):
    """Accept only a complete JSON object with supported, compatible goals."""
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_keys)
        if (not isinstance(obj, dict) or set(obj) != {"goals", "ordered"}
                or type(obj["ordered"]) is not bool
                or not isinstance(obj["goals"], list)
                or not 1 <= len(obj["goals"]) <= len(PARTS)):
            return None
        goals = []
        for row in obj["goals"]:
            if (not isinstance(row, dict) or set(row) != {"kind", "pick", "size", "seat"}
                    or row["kind"] not in KINDS or row["pick"] not in PICKS
                    or row["seat"] not in DESTINATIONS[row["kind"]]
                    or (row["size"] is not None and row["size"] not in SIZES[row["kind"]])):
                return None
            goals.append(Goal(**row))
        return GoalSpec(tuple(goals), obj["ordered"])
    except (ValueError, TypeError):
        return None


PART = re.compile(r"\b(bolt|nut|washer)s?\b")
SIZE = re.compile(r"\bm[\s-]*(\d+)(?:\s*[x×]\s*\d+)?\b")
SMALL = r"\b(?:small(?:er|est)?|short(?:er|est)?)\b"
LARGE = r"\b(?:larg(?:e|er|est)|big(?:ger|gest)?|long(?:er|est)?)\b"
SEAT = re.compile(r"\b(tray|holes?|bores?|(?:hex\s+)?(?:pockets?|recess(?:es)?))\b")
LANDMARK = re.compile(
    r"\b(near(?:er|est)?|clos(?:er|est)|farth?(?:er|est)|furth(?:er|est))"
    r"\s+(?:(?:to|from)\s+)?(?:the\s+)?"
    r"(?:(m[\s-]*\d+)\s+)?(tray|fixture|robot|holes?|bores?|(?:hex\s+)?pockets?)\b"
)


def _goal(text, default_seat=None):
    reference = LANDMARK.search(text)
    pick = "any"
    if reference:
        direction, size, landmark = reference.groups()
        landmark = landmark.rstrip("s")
        if landmark not in ("tray", "fixture", "robot"):
            if not size:
                return None
            landmark = ("hex_" if "pocket" in landmark else "bore_") + re.sub(r"[\s-]", "", size)
        pick = ("nearest:" if direction.startswith(("near", "clos")) else "farthest:") + landmark
        if pick not in PICKS:
            return None
        text = text[:reference.start()] + " " + text[reference.end():]
    destinations = list(SEAT.finditer(text))
    if len(destinations) > 1 or not (destinations or default_seat):
        return None
    partial = text[:destinations[0].start()] if destinations else text
    kinds = set(PART.findall(partial))
    if len(kinds) != 1:
        return None
    kind = kinds.pop()
    sizes = SIZE.findall(text)
    if len(set(sizes)) > 1:
        return None
    size = "m" + sizes[0] if sizes else None
    if size is not None and size not in SIZES[kind]:
        return None
    if destinations:
        destination = destinations[0][0]
        seat = ("tray" if destination == "tray" else "matching_bore"
                if destination.startswith(("hole", "bore")) else "matching_hex")
    else:
        seat = default_seat
    if seat not in DESTINATIONS[kind]:
        return None
    if pick == "any":
        if re.search(SMALL, partial):
            pick = "smallest"
        elif re.search(LARGE, partial):
            pick = "largest"
    return Goal(kind, pick, size, seat)


def _unordered(text):
    for boundary in re.finditer(r"\band\b|[;,]", text):
        left, right = text[:boundary.start()].strip(), text[boundary.end():].strip()
        if not left or not right:
            continue
        a, tail = _goal(left), _unordered(right)
        if tail and a is None and all(goal.seat == "tray" for goal in tail):
            a = _goal(left, default_seat="tray")
        if a and tail:
            return (a, *tail)
    goal = _goal(text)
    return (goal,) if goal else ()


def parse_rules(instruction):
    """Parse common part, seat, comparison and temporal expressions."""
    text = re.sub(r"\s+", " ", instruction.casefold()).strip()
    if re.search(r"\b(?:not|never|except)\b|n['’]t\b", text):
        return None
    address = (r"\b(next to|near(?:est|er)?(?: to)?|clos(?:e|est|er)(?: to)?|"
               r"(?:far(?:thest|ther)?|furth(?:er|est)) from) (me|you)\b")
    if any(match[2] == "me" for match in re.finditer(address, text)):
        return None
    text = re.sub(address, lambda m: "farthest from the robot" if m[1].startswith(("far", "fur"))
                  else "nearest to the robot", text)
    text = re.sub(r"\bscrews?\b", "bolt", text)
    text = re.sub(r"\b(?:rings?|spacers?)\b", "washer", text)
    text = re.sub(r"\bsocket(?: holes?)?s?\b", "bore", text)
    text = re.sub(r"\b(?:hex )?slots?\b", "hex pocket", text)
    for match in re.finditer(r"\b(before|after)\b", text):
        left, right = text[:match.start()], text[match.end():]
        initial = not left.strip(" ,.")
        if initial:
            left, sep, right = right.partition(",")
            if not sep:
                continue
        a, b = _unordered(left), _unordered(right)
        if a and b:
            reverse = (match[0] == "after") != initial
            return GoalSpec(b + a if reverse else a + b, True)
        reference = re.fullmatch(r"(?:the )?(bolt|nut|washer)", right.strip(" ,.;"))
        if not initial and len(a) == 2 and reference:
            same = tuple(goal for goal in a if goal.kind == reference[1])
            other = tuple(goal for goal in a if goal.kind != reference[1])
            if same and other:
                return GoalSpec(same + other if match[0] == "after" else other + same, True)
    text = re.sub(r"\band\s+(?=then\b)", "", text)
    chunks = re.split(r"\b(?:then|next(?! to\b)|finally|second)\b", text)
    chunks = [chunk.strip(" ,.;") for chunk in chunks if chunk.strip(" ,.;")]
    if len(chunks) == 1 and re.search(r"\bfirst\b", text):
        candidates = re.split(r"[.;,]|\band\b", chunks[0], maxsplit=1)
        if len(candidates) == 2 and all(_goal(chunk) for chunk in candidates):
            chunks = candidates
    goals = [_unordered(chunk) for chunk in chunks]
    if not goals or not all(goals):
        return None
    flat = tuple(goal for group in goals for goal in group)
    return GoalSpec(flat, len(chunks) > 1 or
                    (len(flat) > 1 and bool(re.search(r"\bfirst\b", text))))


LABEL_SEMANTICS = (
    "Keep modifiers bound to the part they describe, even when pickup and placement are "
    "mentioned in separate clauses. In this kit screw means bolt; ring and spacer mean washer; "
    "socket means bore; slot means hex pocket. 'Next to you' means nearest to the robot base. "
    "The speaker's position ('next to me') is unknown. Do not invent a missing destination."
)


SYSTEM_PROMPT = (
    'Translate the instruction into one JSON object. Use exactly the keys goals and ordered. '
    'Each goal has keys kind, pick, size and seat. Do not output prose or markdown.\n'
    '1. Create one goal for each part being placed, not for pickup verbs or nearby landmarks. '
    'The allowed kinds are bolt, nut and washer.\n'
    '2. Read each destination separately: a hole or bore is ALWAYS "matching_bore"; '
    'a pocket, hex pocket or hex recess is ALWAYS "matching_hex"; only a tray destination is '
    '"tray". A hole, bore or pocket never maps to tray. A tray used as a location reference '
    'does not make it the destination. Never number a seat.\n'
    '3. Use pick "any" unless the instruction selects a size rank or location. '
    'Smaller/shorter means "smallest"; larger/longer means "largest". '
    'Comparing distance uses "nearest:<landmark>" or "farthest:<landmark>". '
    'Landmarks: tray, fixture, robot, bore_m16, bore_m24, bore_m30, hex_m24, hex_m30, hex_m36. '
    'Size is null unless that goal explicitly states an M size. Copy only that size as "m24", '
    'for example. Do not copy sizes across goals. "Matching" and "its own" do not specify a size.\n'
    '4. "And" alone is unordered. "Then", "first", "next", "before", and "after" explicitly '
    'order actions. List goals in execution order: A after B executes B first.\n'
    'If the instruction cannot be represented, return {}.\n' + LABEL_SEMANTICS
)
EXAMPLES = (
    ("Drop the bolt closest to the tray into its hole.",
     '{"goals":[{"kind":"bolt","pick":"nearest:tray","size":null,"seat":"matching_bore"}],"ordered":false}'),
    ("After putting the M33 washer in the tray, fit the larger nut into its pocket.",
     '{"goals":[{"kind":"washer","pick":"any","size":"m33","seat":"tray"},{"kind":"nut","pick":"largest","size":null,"seat":"matching_hex"}],"ordered":true}'),
    ("Put the nut in its pocket after fitting the M24 bolt in its hole.",
     '{"goals":[{"kind":"bolt","pick":"any","size":"m24","seat":"matching_bore"},{"kind":"nut","pick":"any","size":null,"seat":"matching_hex"}],"ordered":true}'),
    ("Put the short bolt into its matching hole and the nut into its pocket.",
     '{"goals":[{"kind":"bolt","pick":"smallest","size":null,"seat":"matching_bore"},{"kind":"nut","pick":"any","size":null,"seat":"matching_hex"}],"ordered":false}'),
    ("Seat the M36 nut in its matching hex pocket and insert the shorter bolt in its bore.",
     '{"goals":[{"kind":"nut","pick":"any","size":"m36","seat":"matching_hex"},{"kind":"bolt","pick":"smallest","size":null,"seat":"matching_bore"}],"ordered":false}'),
    ("Seat the nut in its hex recess before putting the bolt farthest from the fixture in its hole.",
     '{"goals":[{"kind":"nut","pick":"any","size":null,"seat":"matching_hex"},{"kind":"bolt","pick":"farthest:fixture","size":null,"seat":"matching_bore"}],"ordered":true}'),
    ("Put the bolt nearer the tray into its hole; put the nut in the tray.",
     '{"goals":[{"kind":"bolt","pick":"nearest:tray","size":null,"seat":"matching_bore"},{"kind":"nut","pick":"any","size":null,"seat":"tray"}],"ordered":false}'),
    ("The tray is where the M24 nut belongs.",
     '{"goals":[{"kind":"nut","pick":"any","size":"m24","seat":"tray"}],"ordered":false}'),
)


SLOT_PROMPT = (
    "Classify tabletop placement instructions. Use only one header: ordered or unordered. "
    "Then write one placement per line as kind | size | selector | seat, with exactly one label "
    "from each list. Do not write punctuation, JSON, reasoning or bullets in the answer.\n"
    "kind: bolt, nut, washer\n"
    "size: none, m16, m24, m30, m33, m36. Use none unless an M size is explicit for that part.\n"
    "selector: " + ", ".join(sorted(PICKS)) + ". "
    "Use any unless the instruction selects by size rank or distance; shorter means smallest, "
    "longer means largest. A distance landmark is not necessarily the destination.\n"
    "seat: tray, matching_bore, matching_hex. Hole/bore always means matching_bore; "
    "pocket, hex pocket and hex recess always mean matching_hex. Never turn these into tray.\n"
    "And alone is unordered. Then, first, next, before and after are ordered. "
    "List goals in execution order (A after B means B first). If no equivalent exists, output none.\n"
    + LABEL_SEMANTICS
)


def decode_slots(raw):
    lines = raw.strip().splitlines()
    if not 2 <= len(lines) <= len(PARTS) + 1 or lines[0] not in ("ordered", "unordered"):
        return None
    goals = []
    for line in lines[1:]:
        labels = [value.strip() for value in line.split("|")]
        if len(labels) != 4:
            return None
        kind, size, pick, seat = labels
        if (kind not in KINDS or (size != "none" and size not in SIZES[kind])
                or pick not in PICKS or seat not in DESTINATIONS[kind]):
            return None
        goals.append(Goal(kind, pick, None if size == "none" else size, seat))
    return GoalSpec(tuple(goals), lines[0] == "ordered")


def json_messages(instruction):
    return _messages(SYSTEM_PROMPT, EXAMPLES, instruction)


def slot_messages(instruction):
    examples = []
    for phrase, raw in EXAMPLES:
        spec = decode_spec(raw)
        lines = ["ordered" if spec.ordered else "unordered"]
        lines.extend(f"{g.kind} | {g.size or 'none'} | {g.pick} | {g.seat}" for g in spec.goals)
        examples.append((phrase, "\n".join(lines)))
    return _messages(SLOT_PROMPT, examples, instruction)


def _messages(prompt, examples, instruction):
    messages = [{"role": "system", "content": prompt}]
    for example, answer in examples:
        messages.extend(({"role": "user", "content": example},
                         {"role": "assistant", "content": answer}))
    messages.append({"role": "user", "content": instruction})
    return messages


def _gpt_oss_final(raw):
    _, channel, answer = raw.rpartition("<|channel|>final<|message|>")
    return answer.split("<|return|>", 1)[0] if channel else ""


class GptOssInstructionParser:
    def __init__(self, weights):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("GPT-OSS requires a CUDA GPU")
        self.device = "cuda:0"
        config = AutoConfig.from_pretrained(weights, local_files_only=True)
        if config.model_type != "gpt_oss":
            raise ValueError("Expected a local GPT-OSS checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            weights, local_files_only=True, config=config, dtype="auto",
            device_map={"": self.device}, quantization_config=Mxfp4Config(dequantize=True)).eval()
        torch.cuda.synchronize()

    def parse(self, instruction):
        text = self.tokenizer.apply_chat_template(json_messages(instruction), tokenize=False,
                                                 add_generation_prompt=True, reasoning_effort="low")
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=384, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        raw = self.tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=False)
        return decode_spec(_gpt_oss_final(raw))


class ClassifiedInstructionParser:
    def __init__(self, generate, catalog=None):
        self.generate = generate
        self.catalog = catalog

    def classify(self, instruction):
        if self.catalog is not None:
            candidates = self.catalog.candidates(instruction)
            raw = self.generate(self.catalog.messages(instruction, candidates))
            return self.catalog.decode(raw, candidates)[1]
        return decode_slots(self.generate(slot_messages(instruction)))

    def parse(self, instruction):
        return self.classify(instruction) or decode_spec(self.generate(json_messages(instruction)))
