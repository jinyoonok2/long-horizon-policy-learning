import json
import tempfile
import unittest
from pathlib import Path
from navigation_opening.missions import load, prepare


def native_episode():
    return dict(house_index=0, scene_dataset="procthor-10k", data_split="train",
                robot=dict(robot_name="rby1m", init_qpos=dict(base=[1., 0., 0.])),
                task=dict(task_cls="molmo_spaces.tasks.opening_tasks.DoorOpeningTask",
                          door_body_name="door_a", robot_base_pose=[1., 0., 0., 1., 0., 0., 0.]),
                language=dict(task_description="Push the door open"))


class MissionPreparationTests(unittest.TestCase):
    def test_metadata_freezing_preserves_source_and_changes_only_start(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary);source=root/"source.json"
            source.write_text(json.dumps(native_episode()));original=source.read_bytes()
            case = prepare(source, root/"case", [0., 0., 0.])
            frozen, path = load(root/"case/case.json")
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(frozen, case)
            self.assertEqual(json.loads(path.read_text())["task"]["robot_base_pose"][:2], [0., 0.])
            self.assertEqual(case["approach_pose"], [1., 0., 0.])
            self.assertFalse(case["training_dataset_created"])
            self.assertFalse(case["simulator_validated"])

    def test_preparation_refuses_validation_and_trivial_navigation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/"source.json"
            episode=native_episode();episode["data_split"]="val";source.write_text(json.dumps(episode))
            with self.assertRaisesRegex(ValueError,"Train"):
                prepare(source,root/"case",[0.,0.,0.])
            episode["data_split"]="train";source.write_text(json.dumps(episode))
            with self.assertRaisesRegex(ValueError,"0.4"):
                prepare(source,root/"case",[1.,0.,0.])
            self.assertFalse((root/"case").exists())

    def test_source_or_frozen_episode_change_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/"source.json";source.write_text(json.dumps(native_episode()))
            prepare(source,root/"case",[0.,0.,0.])
            (root/"case/episode.json").write_text('{}')
            with self.assertRaisesRegex(ValueError,"Changed"):
                load(root/"case/case.json")

    def test_metadata_cannot_redirect_approach_or_mission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/"source.json";source.write_text(json.dumps(native_episode()))
            prepare(source,root/"case",[0.,0.,0.]);path=root/"case/case.json"
            case=json.loads(path.read_text());case["approach_pose"]=[2.,0.,0.];path.write_text(json.dumps(case))
            with self.assertRaisesRegex(ValueError,"Approach"):
                load(path)


if __name__ == "__main__":
    unittest.main()
