from pathlib import Path
import json
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from navigation_opening.pilot_gate import check
from navigation_opening.recording import TrajectoryRecorder


class PilotGateTests(unittest.TestCase):
    def test_unsuccessful_opening_is_valid_collection_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);folder=root/'episodes/development_000';folder.mkdir(parents=True)
            data=NS(time=0.,qpos=np.zeros(1),qvel=np.zeros(1),ctrl=np.zeros(1))
            task=NS(env=NS(mj_datas=[data]))
            obs={k:np.zeros((2,3,3),dtype=np.uint8) for k in ('head_camera','wrist_camera_l','wrist_camera_r')}
            recorder=TrajectoryRecorder(folder/'trajectory.h5',{})
            recorder.observation(obs,task,{})
            for skill in ('navigate','open'):
                data.time+=.1
                recorder.transition({'base':[.01,0.,0.]},skill,0.,[False],[False],[{}],obs,task,{})
            result=dict(navigation_actions=1,opening_actions=1,physical_actions=2,task_reset_count=1,
                        handoffs=[dict(physics_preserved=True)],full_chain_success=False)
            recorder.close(result=result)
            (folder/'result.json').write_text(json.dumps(result))
            self.assertEqual(check(root)['state'],'passed')
            self.assertFalse(check(root)['opening_success_required'])
            result['opening_actions']=0
            (folder/'result.json').write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError,'both navigation'):
                check(root)
            result['opening_actions']=1
            (folder/'result.json').write_text(json.dumps(result))
            folder.rename(folder.with_name('push_93349'))
            self.assertEqual(check(root, 'push_93349')['case_id'], 'push_93349')
            with self.assertRaisesRegex(ValueError, 'local collection'):
                check(root, '../push_93349')


if __name__=='__main__':
    unittest.main()
