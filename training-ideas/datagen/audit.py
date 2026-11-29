"""Download small pinned metadata files, never the source training videos."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.request import urlopen


SOURCES = {
    "real": ("w3joe/reality-check-dataset", "2eb5cd598faf0d3289081b6f3a0e5fbc12bc406f"),
    "m1": ("RA-1-618/reality-check-m1-bolt-to-tray", "6875d8a301bb6b57b45e6da31400fda6593283cf"),
    "fixture": ("RA-1-618/reality-check-public-task2-fixture", "508e2f681faf887bb3fbe6b373f6a8743482a52a"),
}


def fetch(source, path):
    repo, rev = SOURCES[source]
    with urlopen(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}", timeout=40) as response:
        return json.load(response)


def histogram(rows, field):
    return dict(Counter(value for row in rows for value in row[field]))


def real_rows():
    provenance = fetch("real", "conversion_provenance.json")
    annotations = {row["path"]: row for row in fetch("real", "annotations/task_classifications.json")["recordings"]}
    labels = {"bolt_to_tray": "Move the object from the table into the tray.",
              "nut_to_fixture": "Pick the hex nut and seat it in the matching hexagonal pocket on the fixture.",
              "bolt_to_fixture": "Pick the bolt and insert it into the matching round hole on the fixture."}
    for item in provenance:
        row = annotations[item["source_path"]]
        task = item["task_id"]
        yield {"part": [row["observed_object"]], "size": ["unknown"],
               "seat": [{"bolt_to_fixture": "bore", "nut_to_fixture": "hex"}.get(task, "tray")],
               "order": ["single"], "instruction": [labels[task]], "scene": ["physical real_cell"],
               "lighting": ["unquantified"], "recovery": ["not annotated"],
               "outcome": [row["observed_outcome"]], "frames": item["frames"]}


def sim_rows(source, n):
    with ThreadPoolExecutor(max_workers=12) as pool:
        sides = list(pool.map(lambda i: fetch(source, f"sidecars/{i:04}/episode.json"), range(n)))
    for side in sides:
        ids = side["part_ids"]
        order = side.get("order") or ["bolt"]
        goals = [ids[name] for name in order]
        variation = side["variation"]
        yield {"part": list(ids.values()),
               "size": [re.search(r"_m(\d+)", sku)[1] for sku in ids.values()],
               "seat": ["tray"] if source == "m1" else [
                   ("bore_" if sku.startswith("bolt") else "hex_") + sku.split("_")[1].split("x")[0]
                   for sku in goals],
               "order": [">".join(goals) if len(goals) > 1 else "single"],
               "instruction": [side["instruction"]], "scene": [variation.get("room") or "unknown"],
               "lighting": [f'{int(variation["light"]["kelvin"] // 500) * 500}–'
                            f'{int(variation["light"]["kelvin"] // 500) * 500 + 499} K'
                            if variation.get("light", {}).get("kelvin") is not None else "unquantified"],
               "recovery": [{True: "labeled recovery", False: "not labeled recovery"}
                            .get(side.get("recovery"), "not annotated")],
               "outcome": ["success" if side["success"] else "failure"]}


def audit():
    result = {}
    for source, (repo, revision) in SOURCES.items():
        info = fetch(source, "meta/info.json")
        rows = list(real_rows() if source == "real" else sim_rows(source, info["total_episodes"]))
        if len(rows) != info["total_episodes"]:
            raise ValueError(f"{source} metadata episode count does not agree")
        result[source] = {"repo": repo, "revision": revision, "episodes": len(rows),
                          "frames": info["total_frames"],
                          "counts": {f: histogram(rows, f) for f in rows[0] if f != "frames"}}
    return {"sources": result, "gaps": [
        "Explicit washer and nut tray commands; individually identified bolt sizes and starts.",
        "Different geometry/layouts, part sizes in the correct matching seats, plausible distractors.",
        "Ordered nut-first sequences and alternatives to repeated public bolt-first sequence.",
        "Verified visible failure and corrective behavior, not just successful endpoints.",
        "Repeated layouts across randomized public rooms, lighting and camera variation.",
    ], "limits": "Real recovery and exact sizes are unannotated, not zero. Sim part counts include decoys."}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(audit(), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
