import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import h5py
import numpy as np

from navigation_opening.hierarchy.data import build,read_sample
from navigation_opening.hierarchy.observations import CAMERAS,JOINTS
from navigation_opening.hierarchy.local_vlm import request_body,Config
from navigation_opening.missions import prepare
from navigation_opening.recording import TrajectoryRecorder
from navigation_opening.tests.test_missions import native_episode


def episode(root,name,success):
    folder=root/'episodes'/name
    source=root/(name+'_source.json');source.write_text(json.dumps(native_episode()))
    prepare(source,folder/'inputs/mission',[0.,0.,0.])
    sequence=[dict(id=key,kind=kind,budget=3,parameters={}) for key,kind in
              [('nav','navigate'),('align','align'),('open','replay_opening')]]
    (folder/'inputs/sequence.json').write_text(json.dumps(sequence))
    (folder/'mission').mkdir()
    task=NS(env=NS(mj_datas=[NS(time=0.,qpos=np.zeros(1),qvel=np.zeros(1),ctrl=np.zeros(1))]))
    obs={key:np.zeros((2,3,3),dtype=np.uint8) for key in CAMERAS}
    obs.update(qpos={**{key:np.zeros(1) for key in JOINTS},'base':np.array([999.])},door_state='secret')
    recorder=TrajectoryRecorder(folder/'mission/trajectory.h5',{})
    recorder.observation(obs,task,{'secret_score':1})
    for step in sequence:
        recorder.transition({},step['kind'],0.,[False],[False],{},obs,task,{},stage_id=step['id'])
    recorder.close(result={'success':success})
    outcomes=[dict(step_id=s['id'],success=success if s['id']=='open' else True) for s in sequence]
    result=dict(full_chain_success=success,mission=dict(steps=outcomes))
    (folder/'result.json').write_text(json.dumps(result))
    (folder/'status.json').write_text(json.dumps({'state':'complete'}))
    return folder


class HierarchyDataTests(unittest.TestCase):
    def test_three_stages_and_failed_terminal_keep_inputs_separate_and_match_online_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'plan.json').write_text('{}')
            episode(root,'ok',True);episode(root,'failed',False)
            plan={'source_split':'train','cases':[
                dict(case_id='ok',source={'house':1}),dict(case_id='failed',source={'house':2})]}
            with patch('navigation_opening.hierarchy.data.load_run',return_value=(root,plan)):
                summary=build(root,root/'index',partition='train')
            self.assertEqual(summary['labels'],dict(navigate=2,align=2,open=2,finish=1,stop=1))
            self.assertFalse(summary['success_filter_applied'])
            rows=[json.loads(line) for line in (root/'index/train.jsonl').read_text().splitlines()]
            for row in rows:
                inputs,choice=read_sample(row)
                self.assertEqual(set(inputs),{'context','observation_history'})
                self.assertNotIn('outcome',inputs)
                self.assertNotIn('base',inputs['observation_history'][0]['joints'])
                self.assertTrue(all(f['action_count']<=row['observation'] for f in inputs['observation_history']))
                body=request_body(inputs['context'],inputs['observation_history'],Config())
                self.assertNotIn('secret',json.dumps(body))
                self.assertIn(choice['step_id'],inputs['context']['available_steps'])
            future=dict(rows[0],history=[rows[0]['observation']+1])
            with self.assertRaises(ValueError):read_sample(future)
            with patch('navigation_opening.hierarchy.data.load_run',return_value=(root,plan)):
                with self.assertRaises(FileExistsError):build(root,root/'index',partition='train')

    def test_active_recordings_are_not_opened_and_geometry_exclusions_are_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'plan.json').write_text('{}')
            for key,state in [('active','executing_continuous_mission'),('excluded','no_valid_navigation_start')]:
                folder=root/'episodes'/key;folder.mkdir(parents=True)
                (folder/'status.json').write_text(json.dumps({'state':state}))
            plan={'source_split':'train','cases':[dict(case_id=key,source={'house':i})
                                                 for i,key in enumerate(['active','excluded'])]}
            with patch('navigation_opening.hierarchy.data.load_run',return_value=(root,plan)):
                with patch('navigation_opening.hierarchy.data.h5py.File',side_effect=AssertionError('Must not open active file')):
                    summary=build(root,root/'index',partition='development')
            self.assertEqual(summary['samples'],0);self.assertEqual(len(summary['excluded']),2)

    def test_outcome_disagreement_and_noncausal_stage_order_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'plan.json').write_text('{}')
            folder=episode(root,'bad',True)
            with h5py.File(folder/'mission/trajectory.h5','a') as saved:
                saved.attrs['outcome_json']=json.dumps({'success':False})
            ordered=episode(root,'bad_order',True)
            with h5py.File(ordered/'mission/trajectory.h5','a') as saved:
                saved['transitions/000000'].attrs.update(stage_id='align',skill='align')
                saved['transitions/000001'].attrs.update(stage_id='nav',skill='navigate')
            plan={'source_split':'train','cases':[dict(case_id='bad',source={'house':1}),
                                                dict(case_id='bad_order',source={'house':2})]}
            with patch('navigation_opening.hierarchy.data.load_run',return_value=(root,plan)):
                summary=build(root,root/'index',partition='development')
            self.assertEqual(summary['samples'],0)
            self.assertIn('outcome',summary['excluded'][0]['reason'])
            self.assertIn('violate',summary['excluded'][1]['reason'])
