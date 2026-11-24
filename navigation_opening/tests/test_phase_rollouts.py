import base64
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from navigation_opening.hierarchy.phase_prompt import SYSTEM
from navigation_opening.hierarchy.phase_server import decode_messages,generation_finish_reason
from navigation_opening.hierarchy.rollouts import select_cases, report, gate


class PhaseRolloutTests(unittest.TestCase):
    def test_actual_generation_eos_is_accepted_when_tokenizer_eos_differs(self):
        self.assertEqual(generation_finish_reason([10,11,100],100,101),'stop')
        self.assertEqual(generation_finish_reason([10,11,101],[100,102],101),'stop')
        self.assertEqual(generation_finish_reason([10,11,99],[100,102],101),'length')
        self.assertEqual(generation_finish_reason([],100,101),'length')

    def test_selection_uses_only_recorded_development_identity_not_success(self):
        cases=[dict(case_id=f'c{i}',house=i,instruction=('Push' if i%2 else 'Pull')+' the door open',
                    partition='development' if i<20 else 'train') for i in range(40)]
        split=dict(cases=cases)
        dataset=dict(episodes=[dict(case_id=c['case_id'],partition=c['partition'],success=i%3==0)
                               for i,c in enumerate(cases)])
        first,meta=select_cases(split,dataset)
        dataset['episodes'].reverse()
        for row in dataset['episodes']:row['success']=not row['success']
        second,_=select_cases(split,dataset)
        self.assertEqual(first,second)
        self.assertEqual(len(first),10)
        self.assertEqual(sum(r['instruction'].startswith('Push') for r in first),5)
        self.assertFalse(meta['opening_success_filter_applied'])
        self.assertTrue(all(r['partition']=='development' for r in first))

    def test_camera_decode_retains_training_text_and_rejects_external_images(self):
        buffer=io.BytesIO();Image.new('RGB',(20,10)).save(buffer,format='PNG')
        url='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
        request=[dict(role='system',content=SYSTEM),dict(role='user',content=[
            dict(type='text',text='instruction and observed joints'),dict(type='image_url',image_url=dict(url=url))])]
        result=decode_messages(request)
        self.assertEqual(result[1]['content'][0]['text'],'instruction and observed joints')
        self.assertEqual(result[1]['content'][1]['image'].size,(20,10))
        bad=copy.deepcopy(request);bad[1]['content'][1]['image_url']['url']='file:///private.png'
        with self.assertRaises(ValueError):decode_messages(bad)
        bad=copy.deepcopy(request);bad[0]['content']='next answer is open'
        with self.assertRaises(ValueError):decode_messages(bad)

    def test_reports_keep_method_failures_and_technical_failures_in_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'episodes/c0';folder.mkdir(parents=True)
            good=dict(full_chain_success=True,score=dict(native_opening_success=True))
            wrong=dict(full_chain_success=False,score=dict(native_opening_success=False),reason='invalid_target_or_unavailable_step')
            (folder/'outcomes.json').write_text(json.dumps(dict(case_id='c0',arms=[
                dict(arm='fixed',process_exit=0,result=good),dict(arm='base',process_exit=0,result=wrong),
                dict(arm='adapted',process_exit=1,result=None)])))
            with patch('navigation_opening.hierarchy.rollouts.load',return_value=(root,dict(cases=[dict(case_id='c0')]))):
                result=report(root)
            self.assertEqual(result['arms']['base']['invalid_model_decisions'],1)
            self.assertEqual(result['arms']['adapted']['attempted'],1)
            self.assertEqual(result['arms']['adapted']['technical_errors'],1)
            self.assertEqual(result['arms']['fixed']['successful_missions'],1)

    def test_integration_gate_does_not_expand_without_actual_opening_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            summary=dict(cases=[dict(arms=[]),dict(arms=[])],arms={a:dict(attempted=2) for a in ('fixed','base','adapted')})
            with patch('navigation_opening.hierarchy.rollouts.load',return_value=(root,dict(cases=list(range(10))))), \
                 patch('navigation_opening.hierarchy.rollouts.report',return_value=summary), \
                 patch('navigation_opening.hierarchy.rollouts.submit_stage') as submit:
                gate(root)
            submit.assert_not_called()
            self.assertEqual(json.loads((root/'gate.json').read_text())['state'],'held')
