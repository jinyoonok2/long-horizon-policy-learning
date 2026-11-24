import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from navigation_opening.sequences import pilot


def sources():
    rows=[]
    for i in range(300):
        for j in range(2):
            rows.append(dict(source_split="train",valid_trajectory_mask=True,recorded_success=True,
                task_description=("Push" if i<150 else "Pull")+" the door open",house=i,
                part=0,h5=f"house_{i}.h5",trajectory=f"traj_{j}",pose_eligible=False))
    return rows


class GenerationCampaignTests(unittest.TestCase):
    def test_seeded_house_sampling_is_balanced_unique_and_independent_of_inventory_order(self):
        rows=sources()
        rows += [dict(rows[0],source_split="val",house=9999),
                 dict(rows[0],valid_trajectory_mask=False,house=9998),
                 dict(rows[0],recorded_success=False,house=9997)]
        selected=pilot.select(rows,per_instruction=100,selection_seed=42)
        self.assertEqual(selected,pilot.select(list(reversed(rows)),per_instruction=100,selection_seed=42))
        self.assertEqual(len(selected),200)
        self.assertEqual(len({r["house"] for r in selected}),200)
        self.assertTrue(all(r["house"]<300 for r in selected))
        self.assertTrue(all(r["task_description"].startswith("Push" if i%2==0 else "Pull")
                            for i,r in enumerate(selected)))
        self.assertNotEqual(selected,pilot.select(rows,per_instruction=100,selection_seed=43))

    def test_shared_houses_never_appear_twice_and_shortages_do_not_underfill(self):
        rows=sources()
        rows += [dict(row,task_description="Pull the door open") for row in rows[:100]]
        selected=pilot.select(rows,per_instruction=100,selection_seed=42)
        self.assertEqual(len({r["house"] for r in selected}),200)
        with self.assertRaises(ValueError):
            pilot.select(rows,per_instruction=200,selection_seed=42)
        with self.assertRaises(ValueError):
            pilot.select(rows,per_instruction=0)

    def test_fresh_200_case_plan_uses_validated_execution_and_records_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);inventory=root/"sources/demonstrations/molmobot/inventory"
            inventory.mkdir(parents=True)
            (inventory/"train_trajectories.jsonl").write_text("".join(json.dumps(r)+"\n" for r in sources()))
            with patch.object(pilot.subprocess,"check_output",return_value="frozen_revision"):
                pilot.freeze(root,root/"run",per_instruction=100,selection_seed=42,
                             navigation_heading_mode="path_then_final_alignment")
            plan=json.loads((root/"run/plan.json").read_text())
            self.assertEqual(len(plan["cases"]),200)
            self.assertEqual(plan["run_kind"],"train_generation_campaign")
            self.assertEqual(plan["selection_seed"],42)
            self.assertEqual(plan["sampling_limits"]["minimum_path_m"],2.)
            self.assertEqual(plan["sequence"],["navigate","align","replay_opening"])
            self.assertEqual(plan["endpoint_hold_steps"],20)
            self.assertFalse(plan["model_inference"])
            self.assertFalse(plan["replacement_on_failure"])
            self.assertTrue(all(c["seed"]==42 for c in plan["cases"]))
            self.assertEqual(json.loads((root/"run/summary.json").read_text())["states"],{"pending":200})

    def test_matched_pilot_cannot_change_source_cohort(self):
        with self.assertRaisesRegex(ValueError,"frozen source selection"):
            pilot.freeze("unused","unused",baseline_run="unused",per_instruction=100)


if __name__=="__main__":unittest.main()
