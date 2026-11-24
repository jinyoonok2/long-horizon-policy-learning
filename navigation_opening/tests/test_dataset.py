import json
import pickle
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from navigation_opening.dataset import build, select, source_catalog
from navigation_opening.missions import load, prepare
from navigation_opening.source_episodes import ConfigReader
from navigation_opening.tests.test_missions import native_episode


def row(house, task, split="train", valid=True, pose=False):
    return dict(source_split=split, part=0, house=house, h5=f"house_{house}.h5", trajectory="traj_0",
                h5_sha256="frozen", dataset_root="/unused", task_description=f"{task} the door open",
                valid_trajectory_mask=valid, pose_eligible=pose, early_pose_eligible=pose)


class DatasetTests(unittest.TestCase):
    def test_selection_keeps_pose_excluded_sources_and_rejects_house_leakage(self):
        rows = [row(1, "Push"), row(2, "Pull"), row(3, "Push", valid=False)]
        catalog = source_catalog(rows, [row(10, "Push", "val")])
        self.assertEqual([r["house"] for r in select(catalog[:3], 2)], [1, 2])
        self.assertFalse(catalog[2]["eligible"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            source_catalog(rows, [row(1, "Push", "val")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            source_catalog(rows+rows[:1], [])

    def test_val_case_requires_explicit_evaluation_purpose_and_cannot_be_relabelled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            episode = native_episode(); episode["data_split"] = "val"
            source = root/"source.json"; source.write_text(json.dumps(episode))
            with self.assertRaisesRegex(ValueError, "Train"):
                prepare(source, root/"bad", [0., 0., 0.])
            prepare(source, root/"case", [0., 0., 0.], purpose="evaluation")
            case, _ = load(root/"case/case.json")
            self.assertEqual(case["purpose"], "evaluation")
            case["purpose"] = "development"
            (root/"case/case.json").write_text(json.dumps(case))
            with self.assertRaisesRegex(ValueError, "role"):
                load(root/"case/case.json")

    def test_build_freezes_selection_and_keeps_export_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); inventory = root/"inventory"; inventory.mkdir()
            train = [row(1, "Push"), row(2, "Pull"), row(3, "Pull")]
            evaluation = [row(10, "Push", "val"), row(11, "Pull", "val")]
            for name, rows in (("train_trajectories", train), ("test_trajectories", evaluation)):
                (inventory/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))

            def export(source, assets, seed):
                if source["house"] == 2:
                    raise ValueError("missing scene")
                episode = native_episode(); episode["house_index"] = source["house"]
                episode["data_split"] = source["source_split"]
                episode["language"]["task_description"] = source["task_description"]
                return episode, dict(path="unused.xml", sha256="frozen")

            with patch("navigation_opening.source_episodes.export", side_effect=export):
                receipt = build(inventory, root/"assets", root/"output", train_count=2, eval_count=2)
            self.assertEqual(receipt["error_count"], 1)
            self.assertEqual(receipt["prepared_counts"], dict(development=1, evaluation=2))
            self.assertFalse(receipt["pose_label_filter_applied"])
            self.assertFalse(receipt["policy_evaluation_ready"])
            manifest = json.loads((root/"output/manifest.json").read_text())
            self.assertEqual(len(manifest["cases"]), 4)
            self.assertEqual(manifest["cases"][1]["source"]["house"], 2)
            self.assertEqual(manifest["cases"][1]["state"], "source_export_error")
            self.assertTrue(manifest["processing_complete"])
            self.assertEqual(load(root/"output/cases/evaluation_002/mission/case.json")[0]["purpose"], "evaluation")

    def test_released_config_reader_rejects_arbitrary_globals(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            ConfigReader(io.BytesIO(pickle.dumps(eval))).load()


if __name__ == "__main__":
    unittest.main()
