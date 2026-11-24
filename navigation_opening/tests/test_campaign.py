import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import numpy as np
from navigation_opening.campaign import balanced_houses
from navigation_opening.planner_data import build, observation_indices, INPUT_PATHS, CAMERAS, JOINTS
from navigation_opening.recording import TrajectoryRecorder
from navigation_opening.missions import prepare, digest
from navigation_opening.tests.test_missions import native_episode


class CampaignTests(unittest.TestCase):
    def test_house_selection_is_disjoint_balanced_and_ignores_recorded_success(self):
        rows=[dict(house_index=i, instruction=('Push' if i%2 else 'Pull')+' the door open',
                   recorded_success=bool(i%3)) for i in range(30)]
        first=balanced_houses(rows, 10, seed=42)
        second=balanced_houses(rows, 6, seed=43, excluded=[r['house_index'] for r in first])
        self.assertFalse({r['house_index'] for r in first} & {r['house_index'] for r in second})
        self.assertEqual(sum(r['instruction'].startswith('Push') for r in first), 5)
        altered=[dict(r,recorded_success=not r['recorded_success']) for r in rows]
        self.assertEqual([r['house_index'] for r in first],
                         [r['house_index'] for r in balanced_houses(altered,10,seed=42)])
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            balanced_houses(rows, 32, seed=42)

    def test_planner_samples_include_switch_boundary_and_never_future_frames(self):
        indices=observation_indices(['navigate']*18+['open']*12)
        self.assertTrue(set(range(15,22)).issubset(indices))
        self.assertEqual(indices[-1],30)
        self.assertFalse(any('physics' in p or 'scoring' in p or 'door_state' in p or 'object' in p
                             or p.endswith('/base') for p in INPUT_PATHS))

    def test_index_retains_failed_missions_as_aborts_and_excludes_privileged_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            source=root/'source.json';source.write_text(json.dumps(native_episode()))
            prepare(source,root/'mission',[0.,0.,0.])
            case=root/'mission/case.json'
            records=[]
            for name,success in (('success',True),('failure',False)):
                folder=root/'episodes'/name;folder.mkdir(parents=True)
                task=NS(env=NS(mj_datas=[NS(time=0.,qpos=np.zeros(1),qvel=np.zeros(1),ctrl=np.zeros(1))]))
                observation={k:np.zeros((2,3,3),dtype=np.uint8) for k in CAMERAS}
                observation.update(qpos={k:np.zeros(1) for k in JOINTS},door_state=1.,object_poses={'hidden':3.})
                recorder=TrajectoryRecorder(folder/'trajectory.h5',{})
                recorder.observation(observation,task,{})
                for skill in ('navigate','open'):
                    recorder.transition({},skill,0.,[False],[False],{},observation,task,{})
                result={'full_chain_success':success}
                recorder.close(result=result)
                (folder/'result.json').write_text(json.dumps(result))
                records.append(dict(case_id=name,data_partition='train',purpose='development',path=str(case),sha256=digest(case)))
            (root/'collection.json').write_text(json.dumps({'cases':records}))
            summary=build(root)
            self.assertEqual(summary['labels']['train']['stop_success'],1)
            self.assertEqual(summary['labels']['train']['abort'],1)
            self.assertFalse(summary['success_filter_applied'])
            for row in map(json.loads,(root/'planner_data/train.jsonl').read_text().splitlines()):
                self.assertTrue(all(i <= row['observation'] for i in row['history']))
                self.assertEqual(row['input_paths'],list(INPUT_PATHS))


if __name__=='__main__':
    unittest.main()
