import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import h5py
import torch

from navigation_opening.hierarchy.phase_data import split_cases,freeze,materialize
from navigation_opening.hierarchy.phase_prompt import messages,PHASES
from navigation_opening.hierarchy.phase_train import supervised_inputs,metrics
from navigation_opening.tests.test_hierarchy_data import episode
from navigation_opening.tests.test_hierarchy import observation
from navigation_opening.hierarchy.observations import visible


class PhaseLearningTests(unittest.TestCase):
    def cases(self,count=40):
        return [dict(case_id=f'train_{i:03d}',source=dict(house=i,source_split='train',
            task_description=('Push' if i<count//2 else 'Pull')+' the door open')) for i in range(count)]

    def test_split_is_balanced_house_disjoint_and_independent_of_outcomes(self):
        cases=self.cases();split=split_cases(cases,development_per_instruction=3,forced_development=[1,21])
        self.assertEqual(sum(v=='development' for v in split.values()),6)
        self.assertEqual(split['train_001'],'development');self.assertEqual(split['train_021'],'development')
        altered=[dict(c,success=False) for c in reversed(cases)]
        self.assertEqual(split,split_cases(altered,development_per_instruction=3,forced_development=[1,21]))
        for value in ['Push','Pull']:
            self.assertEqual(sum(split[c['case_id']]=='development' and c['source']['task_description'].startswith(value) for c in cases),3)

    def test_materialized_snapshot_keeps_failed_episodes_and_only_whitelisted_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'plan.json').write_text('{}');cases=self.cases(4)
            for i,c in enumerate(cases):
                folder=episode(root,c['case_id'],i!=3)
                with h5py.File(folder/'mission/trajectory.h5','a') as f:
                    f.attrs['metadata_json']=json.dumps({'source':{'house':i,'source_split':'train'}})
            plan=dict(source_split='train',cases=cases)
            with patch('navigation_opening.hierarchy.phase_data.load',return_value=(root,plan)):
                freeze(root,root/'dataset',development_per_instruction=1)
            summary=materialize(root/'dataset')
            self.assertEqual(len(summary['episodes']),4);self.assertEqual(summary['unsupervised_failed_terminals'],1)
            self.assertFalse(summary['answer_masks_in_inputs']);self.assertFalse(summary['official_val_used'])
            rows=[]
            for partition in ['train','development']:
                rows += [json.loads(line) for line in (root/f'dataset/{partition}.jsonl').read_text().splitlines()]
            self.assertEqual(sum(r['phase']=='finish' for r in rows),3)
            self.assertEqual(sum(r['case_id']=='train_003' for r in rows),2)
            self.assertEqual(set(r['phase'] for r in rows),set(PHASES))
            for row in rows:
                packet=messages(row['instruction'],row['frames'],root=root/'dataset')
                text=' '.join(str(x['text']) for m in packet if isinstance(m['content'],list) for x in m['content'] if x['type']=='text')
                self.assertNotIn('door_state',text);self.assertNotIn('available_steps',text)
                self.assertNotIn('base',text);self.assertNotIn('source_outcome',text)

    def test_prompt_ignores_private_fields_and_supervision_masks_the_entire_prompt(self):
        frame=dict(action_count=0,**visible(observation()),phase='secret',available_steps=['secret'])
        class Tokenizer:
            eos_token='<eos>'
            def __call__(self,*args,**kwargs):return {'input_ids':torch.tensor([[7,8]])}
        class Processor:
            tokenizer=Tokenizer()
            def apply_chat_template(self,*args,**kwargs):
                return dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones((1,3),dtype=torch.long),
                            mm_token_type_ids=torch.zeros((1,3),dtype=torch.long),pixel_values=torch.tensor([[.1]]))
        row=dict(instruction='Navigate and open',frames=[frame],phase='open',context={'available_steps':['open']})
        values=supervised_inputs(Processor(),row,None)
        self.assertEqual(values['labels'].tolist(),[[-100,-100,-100,7,8]])
        self.assertEqual(values['mm_token_type_ids'].shape,values['input_ids'].shape)
        self.assertEqual(values['pixel_values'].shape,(1,1))
        with self.assertRaises(ValueError):supervised_inputs(Processor(),row,None,max_length=4)
        prompt=messages(row['instruction'],row['frames'])
        self.assertNotIn('secret',str(prompt))

    def test_metrics_count_invalid_outputs_and_false_completion(self):
        value=metrics(['navigate','open','finish'],['finish',None,'finish'])
        self.assertEqual(value['invalid_outputs'],1);self.assertEqual(value['premature_finish'],1)
        self.assertAlmostEqual(value['accuracy'],1/3)


class PhasePlannerTests(unittest.TestCase):
    def test_phase_request_does_not_expose_next_skill_or_completion_flags(self):
        from navigation_opening.hierarchy.phase_planner import PhaseVLM
        from navigation_opening.hierarchy.local_vlm import Config
        from navigation_opening.hierarchy.observations import History
        history=History();history.add(observation(),0)
        model=PhaseVLM(Config())
        context=dict(instruction='Push the door open',available_steps=['SECRET_ANSWER'],
                     completed_steps=['SECRET_COMPLETED'],target='SECRET_BODY',door_open=True)
        with patch.object(model,'request',return_value='{"phase":"navigate"}') as request:
            model(context,history.packet())
        payload=request.call_args.args[0]
        self.assertNotIn('SECRET',json.dumps(payload))
        self.assertEqual(payload['response_format']['json_schema']['schema']['properties']['phase']['enum'],list(PHASES))

    def test_wrong_phase_is_not_replaced_with_the_controller_answer(self):
        from navigation_opening.hierarchy.phase_planner import PhasePlanner
        context=dict(instruction='Open',target='door_a',available_steps=['approach_door','stop'],
            steps=[dict(step_id='approach_door',skill='navigate',target='door_a'),
                   dict(step_id='open_door',skill='open',target='door_a')])
        model=PhasePlanner(lambda *args:'{"phase":"open"}')
        self.assertEqual(model.choose(context,[]).step_id,'open_door')
        self.assertNotIn('open_door',context['available_steps'])
