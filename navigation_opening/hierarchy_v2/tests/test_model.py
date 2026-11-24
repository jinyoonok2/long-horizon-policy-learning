import base64
import copy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler,HTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from navigation_opening.hierarchy_v2.backend import Config,QwenSupervisor
from navigation_opening.hierarchy_v2.contracts import Command,Decision,Goal,Limits
from navigation_opening.hierarchy_v2.data import load_indices,supervised_inputs,validate_sample
from navigation_opening.hierarchy_v2.observations import History,decision_packet
from navigation_opening.hierarchy_v2.prompt import messages,SCHEMA,SYSTEM
from navigation_opening.hierarchy_v2.serving import decode_messages,finish_reason,validate_adapter
from navigation_opening.missions import digest
from .test_runtime import observation


def packet():
    history=History();history.add(observation(),0)
    return decision_packet(Goal('Navigate and open','The wooden door'),history,None,0,0,[],Limits())


def sample():
    return dict(schema='supervisor_v2_decision',partition='train',house=1,
        label_status='validated',label_source='human_review',inputs=packet(),target={'command':'navigate'})


class ModelContractTests(unittest.TestCase):
    def test_static_command_schema_and_prompt_exclude_privileged_fields(self):
        value=packet();value.update(arrival='SECRET_ARRIVAL',success='SECRET_SUCCESS',available_steps=['SECRET_ANSWER'])
        value['observation_history'][0]['joints']['base']=[123,456,789]
        model=QwenSupervisor();body=model.request_body(value)
        text=json.dumps(body)
        self.assertNotIn('SECRET',text);self.assertNotIn('123',text)
        self.assertEqual(body['response_format']['json_schema']['schema'],SCHEMA)
        value['current_skill']='open';value['recent_commands']=[{'command':'open','action_count':0,'success':'SECRET'}]
        self.assertEqual(model.request_body(value)['response_format']['json_schema']['schema'],SCHEMA)
        self.assertNotIn('SECRET',json.dumps(model.request_body(value)))

    def test_history_has_no_future_and_packet_copies_do_not_mutate_original_sensors(self):
        history=History();obs=observation()
        for i in range(26):history.add(obs,i)
        frames=history.packet()
        self.assertEqual([f['action_count'] for f in frames],[5,15,25])
        frames[-1]['cameras']['head_camera'][:]=255
        self.assertEqual(history.packet()[-1]['cameras']['head_camera'].max(),0)
        with self.assertRaises(ValueError):history.add(obs,25)

    def test_model_decision_parser_rejects_old_phase_schema_and_extra_keys(self):
        self.assertEqual(Decision.parse('{"command":"continue"}').command,Command.CONTINUE)
        for value in ['{"phase":"open"}','{"command":"open","success":true}','{"command":"unknown"}']:
            with self.assertRaises(ValueError):Decision.parse(value)

    def test_local_loopback_uses_v2_prompt_and_parses_decision(self):
        received=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                raw=json.dumps({'model':'fixture','choices':[{'finish_reason':'stop','message':{'content':'{"command":"navigate"}'}}]}).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        server=HTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            model=QwenSupervisor(Config(base_url=f'http://127.0.0.1:{server.server_port}/v1'))
            self.assertEqual(model.choose(packet()).command,Command.NAVIGATE)
            self.assertEqual(model.calls,1)
            self.assertEqual(received[0]['messages'][0]['content'],SYSTEM)
        finally:server.shutdown();server.server_close();thread.join()

    def test_wire_images_decode_and_eos_mismatch_does_not_fake_truncation(self):
        wire=messages(packet(),wire=True)
        decoded=decode_messages(wire)
        self.assertEqual(decoded[1]['content'][-1]['image'].size,(6,4))
        with self.assertRaises(ValueError):decode_messages([{'role':'system','content':'v1 phase prompt'},wire[1]])
        self.assertEqual(finish_reason([1,2,100],100,101),'stop')
        self.assertEqual(finish_reason([1,2,101],[100,102],101),'stop')
        self.assertEqual(finish_reason([1,2,99],100,101),'length')

    def test_old_phase_adapter_cannot_be_presented_as_trained_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'adapter_model.safetensors').write_bytes(b'fixture')
            with self.assertRaises(FileNotFoundError):validate_adapter(root,'rev')
            (root/'task_manifest.json').write_text(json.dumps({'schema':'coarse_phase','training_completed':True,'base_revision':'rev'}))
            with self.assertRaises(ValueError):validate_adapter(root,'rev')
            (root/'task_manifest.json').write_text(json.dumps({'schema':'supervisor_v2_decision','training_completed':False,'base_revision':'rev'}))
            with self.assertRaises(ValueError):validate_adapter(root,'rev')

    def test_v1_phase_labels_and_unvalidated_targets_are_rejected_before_training(self):
        old={'phase':'open','frames':[]}
        with self.assertRaises(ValueError):validate_sample(old)
        value=sample();value['label_status']='candidate'
        with self.assertRaises(ValueError):validate_sample(value)
        value=sample();value['inputs']['correct_next_command']='open'
        with self.assertRaises(ValueError):validate_sample(value)

    def test_only_assistant_decision_tokens_are_supervised(self):
        class Tokenizer:
            eos_token='<eos>'
            def __call__(self,*args,**kwargs):return {'input_ids':torch.tensor([[7,8]])}
        class Processor:
            tokenizer=Tokenizer()
            def apply_chat_template(self,*args,**kwargs):
                return dict(input_ids=torch.tensor([[1,2,3]]),attention_mask=torch.ones((1,3),dtype=torch.long),
                            mm_token_type_ids=torch.zeros((1,3),dtype=torch.long),pixel_values=torch.tensor([[.1]]))
        inputs=supervised_inputs(Processor(),sample(),None)
        self.assertEqual(inputs['labels'].tolist(),[[-100,-100,-100,7,8]])
        self.assertEqual(inputs['pixel_values'].tolist(),[[.10000000149011612]])
        with self.assertRaises(ValueError):supervised_inputs(Processor(),sample(),None,max_tokens=4)

    def test_train_dev_house_overlap_is_rejected(self):
        # JSON camera paths stand in for file references; no images are opened by split validation.
        value=sample()
        for frame in value['inputs']['observation_history']:
            frame['joints']={k:v.tolist() for k,v in frame['joints'].items()}
            frame['cameras']={k:'images/'+k+'.png' for k in frame['cameras']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=root/'train.jsonl';dev=root/'dev.jsonl'
            train.write_text(json.dumps(value)+'\n');other=copy.deepcopy(value);other['partition']='development'
            dev.write_text(json.dumps(other)+'\n')
            with self.assertRaises(ValueError):load_indices(train,dev)
            other['house']=2;dev.write_text(json.dumps(other)+'\n')
            first,second=load_indices(train,dev)
            self.assertEqual((len(first),len(second)),(1,1))


class AdapterIntegrityTests(unittest.TestCase):
    def test_completed_adapter_manifest_is_checked_against_actual_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);weights=root/'adapter_model.safetensors';weights.write_bytes(b'fixture')
            manifest=dict(schema='supervisor_v2_decision',training_completed=True,base_revision='revision',
                weights_sha256={weights.name:digest(weights)})
            (root/'task_manifest.json').write_text(json.dumps(manifest))
            self.assertTrue(validate_adapter(root,'revision')['training_completed'])
            weights.write_bytes(b'changed')
            with self.assertRaises(ValueError):validate_adapter(root,'revision')
            with self.assertRaises(ValueError):validate_adapter(root,'different-revision')


class TrainingFixtureTests(unittest.TestCase):
    def test_interface_fixtures_cannot_enter_training_indices(self):
        value=sample();value['fixture_only']=True
        for frame in value['inputs']['observation_history']:
            frame['joints']={k:v.tolist() for k,v in frame['joints'].items()}
            frame['cameras']={k:'images/'+k+'.png' for k in frame['cameras']}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);first=root/'train.jsonl';second=root/'dev.jsonl'
            first.write_text(json.dumps(value)+'\n')
            other=copy.deepcopy(value);other.update(partition='development',house=2)
            second.write_text(json.dumps(other)+'\n')
            with self.assertRaises(ValueError):load_indices(first,second)


class DecisionLabelSemanticsTests(unittest.TestCase):
    def test_decision_labels_must_match_public_task_order_without_reading_success(self):
        value=sample();value['target']={'command':'continue'}
        with self.assertRaises(ValueError):validate_sample(value)
        value=sample();value['inputs'].update(current_skill='navigate',action_count=20,skill_action_count=20)
        value['target']={'command':'finish'}
        with self.assertRaises(ValueError):validate_sample(value)
        value['target']={'command':'open'}
        self.assertEqual(validate_sample(value).command,Command.OPEN)
        value['inputs'].update(current_skill='open',skill_action_count=5)
        value['target']={'command':'finish'}
        self.assertEqual(validate_sample(value).command,Command.FINISH)

    def test_training_entry_point_rejects_invalid_labels_before_loading_a_model(self):
        from navigation_opening.hierarchy_v2.training import train
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);first=root/'train.jsonl';second=root/'dev.jsonl'
            first.write_text('{"phase":"navigate"}\n');second.write_text('{"phase":"open"}\n')
            with self.assertRaises(ValueError):train(first,second,root,root/'missing_preparation.json',root/'output')
            self.assertFalse((root/'output').exists())
