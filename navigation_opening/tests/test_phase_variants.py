from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from navigation_opening.hierarchy.phase_prompt import select_history
from navigation_opening.hierarchy.phase_planner import PhaseVLM
from navigation_opening.hierarchy.local_vlm import Config
from navigation_opening.hierarchy.phase_train import sample_indices
from navigation_opening.hierarchy.phase_data import fork_history_dataset,validate_history_offsets
from navigation_opening.missions import digest


class PhaseVariantTests(unittest.TestCase):
    def test_history_is_spaced_in_actions_and_handles_episode_start_without_future_frames(self):
        frames=[dict(action_count=i) for i in range(26)]
        self.assertEqual([f['action_count'] for f in select_history(frames,(20,10,0))],[5,15,25])
        self.assertEqual([f['action_count'] for f in select_history(frames[:6],(20,10,0))],[0,5])
        self.assertEqual([f['action_count'] for f in select_history(frames[-3:])],[23,24,25])
        with self.assertRaises(ValueError):select_history(frames[-3:],(20,10,0))
        with self.assertRaises(ValueError):PhaseVLM(Config(history_offsets=(20,10,0)))
        PhaseVLM(Config(history_offsets=(20,10,0),history_frames=21))

    def test_sampler_change_preserves_examples_and_seed_but_changes_class_prior(self):
        rows=[dict(phase='navigate')]*50+[dict(phase='open')]*40+[dict(phase='finish')]*10
        before=list(rows)
        balanced=sample_indices(rows,10000,1,42,class_balanced=True)
        natural=sample_indices(rows,10000,1,42,class_balanced=False)
        self.assertEqual(balanced,sample_indices(rows,10000,1,42,class_balanced=True))
        b=Counter(rows[i]['phase'] for i in balanced);n=Counter(rows[i]['phase'] for i in natural)
        self.assertTrue(3000<b['finish']<3600)
        self.assertTrue(800<n['finish']<1200)
        self.assertEqual(rows,before)

    def test_history_fork_keeps_exact_selection_and_records_parent_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/'old';parent.mkdir()
            original=dict(cases=[dict(case_id='a',house=1,partition='train')],history_offsets=[2,1,0])
            (parent/'split.json').write_text(json.dumps(original))
            (parent/'receipt.json').write_text(json.dumps(dict(split_sha256=digest(parent/'split.json'))))
            (parent/'dataset.json').write_text('{}')
            result=fork_history_dataset(parent,Path(tmp)/'new')
            self.assertEqual(result['cases'],original['cases'])
            self.assertEqual(result['history_offsets'],[20,10,0])
            self.assertEqual(json.loads((parent/'split.json').read_text()),original)
            self.assertEqual(result['parent_dataset_sha256'],digest(parent/'dataset.json'))
        for offsets in [(0,1,2),(20,20,0),(2,-1,0),(2,1,True)]:
            with self.assertRaises(ValueError):validate_history_offsets(offsets)
