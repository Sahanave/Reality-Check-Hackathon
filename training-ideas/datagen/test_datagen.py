import copy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pyarrow.parquet as pq

from export import ACTION_ENCODING, CAMS, dump, write_dataset
from failure_evidence import biased_grasp_executed
from graph import family, jobs_for, run
import modal_app
from specs import examples, fixture_examples, validate
from training_index import chunk_indices, clean_spans


class ValidationTests(unittest.TestCase):
    def test_examples(self):
        for spec in (*examples(), *fixture_examples()):
            with self.subTest(spec=spec["id"]):
                validate(spec)

    def test_reject_wrong_seat_order_and_unlisted_kit(self):
        spec = list(examples())[-1]
        for category, update in (
            ("seat", lambda s: s["goals"][0].update(seat="bore_m30")),
            ("order", lambda s: s.update(ordered=True)),
            ("kit", lambda s: s["parts"][0].update(kit="bolt_m64x200")),
            ("jitter", lambda s: s.update(jitter_m=.1)),
            ("instruction", lambda s: s["instructions"].__setitem__(0, "Put the blue bolt in the hole.")),
        ):
            with self.subTest(category=category):
                bad = copy.deepcopy(spec)
                update(bad)
                with self.assertRaises(Exception):
                    validate(bad)

    def test_reject_ambiguous_decoy(self):
        spec = list(examples())[4]
        spec["instructions"][0] = "Put the bolt in the tray."
        with self.assertRaisesRegex(ValueError, "does not uniquely ground"):
            validate(spec)


class GraphTests(unittest.TestCase):
    def test_split_uses_goal_family_and_disjoint_seeds(self):
        a, b, *_ = examples()
        duplicate = dict(a, id="same_family")
        jobs = jobs_for({"valid": [a, b, duplicate], "round": 1, "seeds": 2,
                         "max_episodes": 40, "attempts": []})
        heldout = {j["seed"] for j in jobs if j["split"] == "heldout"}
        train = {j["seed"] for j in jobs if j["split"] == "train"}
        self.assertTrue(heldout)
        self.assertTrue(train)
        self.assertFalse(train & heldout)
        self.assertEqual(len({j["split"] for j in jobs if j["family"] == family(a)}), 1)

    def test_resume_reuses_checkpoint_without_repeating_work(self):
        seen = []
        fail_once = [True]
        spec = next(examples())

        def lang(node, data):
            seen.append(node)
            return ({"specs": [spec]} if node == "plan" else {"stop": False, "feedback": ""}), {}

        def collect(jobs):
            seen.append("collect")
            self.assertEqual(len(jobs), 1)
            if fail_once and fail_once.pop():
                raise RuntimeError("temporary worker failure")
            return [dict(job, kept=True, reason="success") for job in jobs]

        def export(attempts, gap):
            seen.append("export")
            return {"kept": len(attempts)}

        config = {"gap": {"gaps": []}, "n_specs": 1, "seeds": 2, "max_rounds": 1,
                  "max_episodes": 1, "criteria": {"drop": 10}}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "temporary worker failure"):
                run(Path(tmp), config, lang, collect, export, run_id="first")
            self.assertEqual(run(Path(tmp), config, lang, collect, export, run_id="first")["report"], {"kept": 1})
            self.assertEqual(run(Path(tmp), config, lang, collect, export, run_id="first")["report"], {"kept": 1})
            with self.assertRaisesRegex(ValueError, "output directory belongs to another"):
                run(Path(tmp), config, lang, collect, export, run_id="second")
            records = [json.loads(line) for line in (Path(tmp) / "trace.jsonl").read_text().splitlines()]
        self.assertEqual(seen, ["plan", "collect", "collect", "critique", "export"])
        self.assertEqual([r["node"] for r in records], ["plan", "verify", "rollout", "rollout", "critique", "finish"])


class DeadlineTests(unittest.TestCase):
    def test_expired_round_recovers_cached_attempt_without_dispatching_gpu_work(self):
        cached, missing = {"key": "complete"}, {"key": "missing"}
        row = {**cached, "kept": True}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump(root / "attempts" / cached["key"] / "meta.json", row)
            self.assertEqual(modal_app.cached_job(root, cached), row)
            self.assertIsNone(modal_app.cached_job(root, missing))
            for parallel in (False, True):
                with (patch.object(modal_app, "worker") as worker,
                      patch.object(modal_app, "batch_worker") as batch,
                      patch.object(modal_app, "load_cached") as cache):
                    cache.remote.return_value = [row]
                    self.assertEqual(modal_app.collect_jobs("run", [missing, cached], 1, parallel), [row])
                    cache.remote.assert_called_once_with("run", [missing, cached])
                    worker.remote.assert_not_called()
                    batch.remote.assert_not_called()


class FailureEvidenceTests(unittest.TestCase):
    def test_only_executed_biased_closures_count(self):
        rows = [(None, [1.], None, "injected_grasp"),
                (None, [0.2], None, "grasp")]
        self.assertFalse(biased_grasp_executed(rows))
        self.assertTrue(biased_grasp_executed([*rows, (None, [0.2], None, "injected_grasp")]))


class TrainingIndexTests(unittest.TestCase):
    def test_excludes_chunks_crossing_injection_or_episode_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump(root / "training_index.json", {"fps": 20, "episodes": [
                {"start_index": 0, "length": 5, "clean_spans": clean_spans([True, True, False, True, True])},
                {"start_index": 5, "length": 4, "clean_spans": clean_spans([True, True, True, False])},
            ]})
            self.assertEqual(chunk_indices(root, range(2)), [0, 3, 5, 6])
            self.assertEqual(chunk_indices(root, range(3)), [5])
            self.assertEqual(chunk_indices(root, [-1, 0]), [1, 4, 6, 7])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class ExportTests(unittest.TestCase):
    def test_exports_aligned_video_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "attempt"
            source.mkdir()
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=black:s=640x360:r=20", "-frames:v", "2",
                            "-c:v", "libx264", "-threads", "1", str(source / "left.mp4")], check=True)
            for cam in CAMS[1:]:
                shutil.copyfile(source / "left.mp4", source / f"{cam}.mp4")
            start, end = [0.] * 7, [.01] * 7
            target = [.02] * 6 + [.5]
            safe = {"speed_scaled": {}, "safety_peaks": {}}
            dump(source / "rows.json", [(start, target, [0.] * 6, "inject", False, safe),
                                        (end, target, [0.] * 6, "recover", True, safe)])
            meta = dict(instruction="Put the nut in the tray.", steps=2, kept=True, clamps={},
                        protective_stop=None, action_encoding=ACTION_ENCODING)
            root = Path(tmp) / "dataset"
            self.assertEqual(write_dataset(root, [(source, meta)]), {"episodes": 1, "frames": 2})
            index = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
            self.assertEqual(index[0]["videos/observation.images.left/to_timestamp"], .1)
            rows = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pylist()
            self.assertNotEqual(rows[0]["action"], rows[1]["observation.state"])
            for observed, commanded in zip(rows[0]["action"], target):
                self.assertAlmostEqual(observed, commanded)
            for observed, measured in zip(rows[1]["observation.state"], end):
                self.assertAlmostEqual(observed, measured)
            sidecar = json.loads((root / "sidecars/000000.json").read_text())
            self.assertEqual(sidecar["learn"], [False, True])
            self.assertEqual(sidecar["safety"], [safe, safe])
            self.assertEqual(chunk_indices(root, [0]), [1])
            with self.assertRaisesRegex(ValueError, "unverified rollout"):
                write_dataset(root, [(source, dict(meta, clamps={"joint_clamp": 1}))])
            with self.assertRaisesRegex(ValueError, "expected commanded action labels"):
                write_dataset(root, [(source, dict(meta, action_encoding=None))])


if __name__ == "__main__":
    unittest.main()
