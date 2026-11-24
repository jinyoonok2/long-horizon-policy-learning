import unittest
import tempfile
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np

from navigation_opening.grasp_audit import audit_recording, contact_statistics, scalar


class GraspAuditTests(unittest.TestCase):
    def test_interrupted_contact_can_pass_cumulative_but_not_consecutive(self):
        result=contact_statistics([True]*15+[False]+[True]*15,[False]*30+[True])
        self.assertTrue(result['cumulative30_by_first_success'])
        self.assertFalse(result['consecutive30_by_first_success'])
        self.assertFalse(result['consecutive30_ending_at_first_success'])
        self.assertEqual(result['longest_contact_run_through_first_success'],15)

    def test_contact_after_success_cannot_qualify(self):
        result=contact_statistics([False]*6+[True]*40,[False]*5+[True]*41)
        self.assertEqual(result['contact_frames_total'],40)
        self.assertEqual(result['contact_frames_through_first_success'],0)
        self.assertFalse(result['cumulative30_by_first_success'])

    def test_success_observation_is_included_at_exact_threshold(self):
        result=contact_statistics([True]*30,[False]*29+[True])
        self.assertTrue(result['cumulative30_by_first_success'])
        self.assertTrue(result['consecutive30_ending_at_first_success'])
        self.assertEqual(result['first_success_observation'],29)

    def test_earlier_contact_does_not_imply_contact_at_opening(self):
        result=contact_statistics([True]*40+[False]*5,[False]*44+[True])
        self.assertTrue(result['consecutive30_by_first_success'])
        self.assertFalse(result['contact_at_first_success'])
        self.assertFalse(result['consecutive30_ending_at_first_success'])

    def test_no_success_is_not_a_qualified_open(self):
        result=contact_statistics([True]*40,[False]*40)
        self.assertFalse(result['opening_success'])
        self.assertFalse(result['cumulative30_by_first_success'])
        self.assertIsNone(result['contact_frames_through_first_success'])

    def test_missing_target_signal_is_not_treated_as_no_contact(self):
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory)/'missing.h5','w') as data:
                group=data.create_group('task_info')
                with self.assertRaisesRegex(ValueError,'Required signal missing'):
                    scalar(group,'handle_grasped',boolean=True)

    def test_nonbinary_signal_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory)/'invalid.h5','w') as data:
                data.create_dataset('handle_grasped',data=np.nan)
                with self.assertRaisesRegex(ValueError,'Expected binary signal'):
                    scalar(data,'handle_grasped',boolean=True)

    def test_recording_audit_preserves_file_and_separates_opening_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'mission').mkdir()
            output=root/'audit'
            (output/'signals').mkdir(parents=True)
            (output/'cases').mkdir()
            path=root/'mission/trajectory.h5'
            with h5py.File(path,'w') as data:
                data.attrs['complete']=True
                data.attrs['metadata_json']=json.dumps({'source':{'house':123}})
                data.attrs['outcome_json']=json.dumps({'success':True,'steps':[
                    {'kind':'navigate','actions':30},{'kind':'replay_opening','actions':10}]})
                for index in range(41):
                    obs=data.create_group(f'observations/{index:06d}')
                    obs.create_dataset('inputs/task_info/handle_grasped',data=True)
                    obs.create_dataset('inputs/task_info/success',data=index==40)
                    obs.create_dataset('scoring/native_opening_success',data=index==40)
                    obs.create_dataset('physics/time',data=index*.1)
                for index in range(40):
                    t=data.create_group(f'transitions/{index:06d}')
                    t.attrs['skill']='navigate' if index<30 else 'replay_opening'
            stat=path.stat()
            checksum=hashlib.sha256(path.read_bytes()).hexdigest()
            case=dict(case_id='fixture',house=123,partition='train',instruction='Push the door open',
                      recording_directory=str(root),recording_identity=dict(
                          bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,observations=41,actions=40))
            result=audit_recording(case,output)
            self.assertTrue(result['cumulative30_by_first_success'])
            self.assertFalse(result['opening_cumulative30_by_first_success'])
            self.assertEqual(result['opening_contact_frames_through_first_success'],11)
            self.assertEqual(result['contact_frames_before_opening'],30)
            self.assertEqual(checksum,hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    unittest.main()
