"""Export verified rollouts in the competition's LeRobot v3 layout."""

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from training_index import clean_spans


CAMS = ("left", "right", "wrist")
FPS = 20
ACTION_ENCODING = "absolute_commanded_target"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n")
    tmp.replace(path)


def parquet(root, name, table):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    axis = 0
    result = {k: fun(x, axis=axis).tolist() for k, fun in (
        ("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    result.update({"count": [len(x)], **{f"q{q:02d}": np.quantile(x, q / 100, axis=axis).tolist()
                                         for q in (1, 10, 50, 90, 99)}})
    return result


def features():
    result = {}
    for key, names in (("observation.state", JOINTS + ["gripper_opening"]),
                       ("observation.velocity", JOINTS), ("action", JOINTS + ["gripper_opening"])):
        result[key] = {"dtype": "float32", "shape": [len(names)], "names": names}
    for key, kind in (("timestamp", "float32"), ("next.done", "bool"),
                      *((key, "int64") for key in ("index", "task_index", "frame_index", "episode_index"))):
        result[key] = {"dtype": kind, "shape": [1], "names": None}
    for cam in CAMS:
        result[f"observation.images.{cam}"] = {"dtype": "video", "shape": [360, 640, 3],
            "names": ["height", "width", "channels"], "info": {
                "video.height": 360, "video.width": 640, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                "video.fps": FPS, "video.channels": 3, "has_audio": False, "is_depth_map": False}}
    return result


def verify_video(path, n):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,codec_name", "-of", "json", str(path)])
    info, = json.loads(out)["streams"]
    if (info["width"], info["height"], info["avg_frame_rate"], int(info["nb_frames"]), info["codec_name"]) != (
            640, 360, "20/1", n, "h264"):
        raise ValueError(f"invalid video: {path} {info}")


def frame_sheet(root, source, meta, name):
    n = meta["steps"]
    events = [event for event in meta["events"] if event["type"] in ("inject", "failure_observed")]
    frames = [0, *(min(n - 1, event["frame"]) for event in events[:2]), n - 1]
    sheet = Image.new("RGB", (320 * len(frames), 205 * len(CAMS)))
    draw = ImageDraw.Draw(sheet)
    from io import BytesIO
    for r, cam in enumerate(CAMS):
        for c, frame in enumerate(frames):
            data = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(frame / FPS), "-i",
                str(source / f"{cam}.mp4"), "-frames:v", "1", "-vf", "scale=320:180",
                "-f", "image2pipe", "-c:v", "mjpeg", "-threads", "1", "pipe:1"])
            sheet.paste(Image.open(BytesIO(data)), (320*c, 205*r))
            draw.text((320*c+5, 205*r+183), f"{cam} • {frame/FPS:.2f}s", fill="white")
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def write_dataset(root, attempts):
    root.mkdir(parents=True, exist_ok=True)
    if not attempts:
        return {"episodes": 0, "frames": 0}
    phrases = sorted({meta["instruction"] for _, meta in attempts})
    tasks = {phrase: idx for idx, phrase in enumerate(phrases)}
    # Preserve the task string as the parquet index, as LeRobot v3 expects.
    task_table = pa.Table.from_pydict({"task_index": range(len(phrases)), "task": phrases})
    metadata = {"index_columns": ["task"], "column_indexes": [], "columns": [
        {"name": k, "field_name": k, "pandas_type": t, "numpy_type": d, "metadata": None}
        for k, t, d in (("task_index", "int64", "int64"), ("task", "unicode", "object"))],
        "pandas_version": "2.2.3"}
    parquet(root, "meta/tasks.parquet", task_table.replace_schema_metadata(
        {b"pandas": json.dumps(metadata).encode()}))
    episode_data, training_index, aggregate = [], [], {}
    offset = 0
    schema = features()
    for ix, (source, meta) in enumerate(attempts):
        n = meta["steps"]
        chunk, file = divmod(ix, 1000)
        rows = json.loads((source / "rows.json").read_text())
        if not meta["kept"] or meta["protective_stop"] or any(meta["clamps"].values()) or len(rows) != n or not n:
            raise ValueError(f"unverified rollout {source}")
        if meta.get("action_encoding") != ACTION_ENCODING:
            raise ValueError(f"expected commanded action labels: {source}")
        state, action, velocity, phase, learn, safety = zip(*rows)
        if (any(s.get("protective_stop") or any(s["speed_scaled"].values()) for s in safety)
                or not all(np.isfinite(v).all() for v in (state, action, velocity))):
            raise ValueError(f"unsafe or non-finite rollout: {source}")
        data = {"observation.state": state, "observation.velocity": velocity, "action": action,
                "timestamp": np.arange(n)/FPS, "frame_index": list(range(n)),
                "index": list(range(offset, offset+n)), "episode_index": [ix]*n,
                "task_index": [tasks[meta["instruction"]]]*n, "next.done": [False]*(n-1)+[True]}
        arrays = {}
        ep = {"episode_index": ix, "tasks": [meta["instruction"]], "length": n,
              "data/chunk_index": chunk, "data/file_index": file, "dataset_from_index": offset,
              "dataset_to_index": offset+n, "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
        for key, values in data.items():
            dtype = {"float32": pa.float32(), "bool": pa.bool_(), "int64": pa.int64()}[schema[key]["dtype"]]
            width = schema[key]["shape"][0]
            arrays[key] = pa.array(values, type=pa.list_(dtype, width) if width > 1 else dtype)
            as_matrix = np.asarray(values).reshape(n, width)
            aggregate.setdefault(key, []).append(as_matrix)
            ep.update({f"stats/{key}/{stat}": val for stat, val in summary(as_matrix).items()})
        parquet(root, DATA.format(chunk_index=chunk, file_index=file), pa.table(arrays))
        for cam in CAMS:
            key = f"observation.images.{cam}"
            src = source / f"{cam}.mp4"
            verify_video(src, n)
            dst = root / VIDEO.format(chunk_index=chunk, file_index=file, video_key=key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            prefix = f"videos/{key}/"
            ep.update({prefix + k: v for k, v in (
                ("chunk_index", chunk), ("file_index", file), ("from_timestamp", 0.), ("to_timestamp", n/FPS))})
        episode_data.append(ep)
        dump(root / "sidecars" / f"{ix:06}.json", dict(meta, episode_index=ix, phase=phase,
                                                      learn=learn, safety=safety))
        training_index.append({"start_index": offset, "length": n, "clean_spans": clean_spans(learn)})
        offset += n
    parquet(root, "meta/episodes/chunk-000/file-000.parquet", pa.Table.from_pylist(episode_data))
    dump(root / "meta/stats.json", {k: summary(np.concatenate(v)) for k, v in aggregate.items()})
    dump(root / "meta/info.json", {"codebase_version": "v3.0", "robot_type": "ur12e_robotiq_2f140",
         "total_episodes": len(attempts), "total_frames": offset, "total_tasks": len(phrases),
         "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200,
         "fps": FPS, "splits": {"train": f"0:{len(attempts)}"}, "data_path": DATA,
         "video_path": VIDEO, "features": schema})
    dump(root / "training_index.json", {"fps": FPS, "episodes": training_index})
    return {"episodes": len(attempts), "frames": offset}


def export(root, rows, gap):
    attempts = [(root / row["path"], row) for row in rows if row["kept"]]
    splits = {name: write_dataset(root / "datasets" / name,
                                  [(p, m) for p, m in attempts if m["split"] == name])
              for name in ("train", "heldout")}
    train = [r for r in rows if r["split"] == "train"]
    heldout = [r for r in rows if r["split"] == "heldout"]
    assert not ({r["seed"] for r in train} & {r["seed"] for r in heldout})
    assert not ({r["family"] for r in train} & {r["family"] for r in heldout})
    lines = ["# Recovery demonstration report", "", f"Accepted {len(attempts)} of {len(rows)}.", "",
             "| Spec | Split | Failure | Seed | Steps | Outcome |",
             "|---|---|---|---:|---:|---|"]
    for r in rows:
        lines.append(f'| {r["spec"]["id"]} | {r["split"]} | {r["failure"]} | {r["seed"]} | '
                     f'{r["steps"]} | {r["reason"].replace("|", "/")} |')
    by_failure = dict(Counter(row["failure"] for _, row in attempts))
    by_spec = {key: {"attempted": sum(r["spec"]["id"] == key for r in rows),
                     "kept": sum(row["spec"]["id"] == key for _, row in attempts)}
               for key in sorted({r["spec"]["id"] for r in rows})}
    coverage = {k: dict(Counter(v for _, r in attempts for v in fn(r))) for k, fn in (
        ("kit", lambda r: [p["kit"] for p in r["spec"]["parts"]]),
        ("seat", lambda r: [g["seat"] for g in r["spec"]["goals"]]),
        ("ordered", lambda r: [str(r["spec"]["ordered"])]),
        ("rooms", lambda r: [r["room"]]), ("instructions", lambda r: [r["instruction"]]))}
    summary_data = {"splits": splits, "by_failure": by_failure, "by_spec": by_spec,
                    "coverage": coverage, "attempted": len(rows), "kept": len(attempts),
                    "protective_stops": sum(bool(row["protective_stop"]) for row in rows),
                    "clamped_attempts": sum(any(row["clamps"].values()) for row in rows),
                    "worker_seconds": sum(row["wall_s"] for row in rows)}
    lines.extend(["", "## Coverage vs source gaps", "", *[f"- {g}" for g in gap["gaps"]],
                  "", "```json", json.dumps(summary_data, indent=2), "```", ""])
    for i, (src, row) in enumerate(attempts[:3]):
        path = f"examples/episode-{i}.jpg"
        frame_sheet(root, src, row, path)
        lines.append(f'![{row["failure"]} frame sheet]({path})')
    (root / "report.md").write_text("\n".join(lines) + "\n")
    dump(root / "summary.json", summary_data)
    return summary_data
