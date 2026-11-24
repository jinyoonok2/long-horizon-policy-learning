import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import h5py
import numpy as np
from PIL import Image

from navigation_opening.recording import TrajectoryRecorder


class RecordingTests(unittest.TestCase):
    def test_lossless_cameras_actions_and_terminal_observation_align(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"trajectory.h5"
            data=NS(time=0.,qpos=np.array([0.,0.]),qvel=np.zeros(2),ctrl=np.zeros(2))
            task=NS(env=NS(mj_datas=[data]))
            image=np.arange(8*9*3,dtype=np.uint8).reshape(8,9,3)
            observation=dict(head_camera=image,qpos={"robot/arm":np.array([.1,.2])},task="Open the door")
            recorder=TrajectoryRecorder(path,dict(case="fixed"))
            recorder.observation(observation,task,dict(success=False))
            data.time=.1;data.qpos[:]=[.2,.3]
            recorder.transition(dict(base=np.array([.05,0.,0.])),"navigate",[0.],[False],[False],
                                [dict(success=False)],observation,task,dict(success=False))
            recorder.close(result=dict(status="failed"))
            with h5py.File(path,"r") as saved:
                self.assertEqual(saved.attrs['observations'],2)
                self.assertEqual(saved.attrs['transitions'],1)
                self.assertTrue(saved.attrs['complete'])
                self.assertEqual(json.loads(saved.attrs['outcome_json'])['status'],'failed')
                frame=saved['observations/000000/inputs/head_camera'][:]
                np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(frame.tobytes()))),image)
                np.testing.assert_array_equal(saved['observations/000001/physics/qpos'][:],[.2,.3])
                self.assertIn('robot%2Farm',saved['observations/000000/inputs/qpos'])
                transition=saved['transitions/000000']
                self.assertEqual(transition.attrs['skill'],'navigate')
                self.assertEqual(transition.attrs['to_observation'],1)

    def test_execution_error_keeps_partial_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"trajectory.h5"
            data=NS(time=0.,qpos=np.zeros(1),qvel=np.zeros(1),ctrl=np.zeros(1))
            recorder=TrajectoryRecorder(path,{})
            recorder.observation(dict(qpos=[0.]),NS(env=NS(mj_datas=[data])),{})
            recorder.close(error="model initialization failed")
            with h5py.File(path,"r") as saved:
                self.assertFalse(saved.attrs['complete'])
                self.assertEqual(saved.attrs['observations'],1)
                self.assertEqual(saved.attrs['transitions'],0)
                self.assertIn('error',json.loads(saved.attrs['outcome_json']))


if __name__ == '__main__':
    unittest.main()
