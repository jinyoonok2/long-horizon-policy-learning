import io
import json
from http.server import BaseHTTPRequestHandler,HTTPServer
import threading
import unittest
from unittest.mock import patch

from navigation_opening.hierarchy.local_vlm import Config,LocalVLM,request_body
from navigation_opening.hierarchy.observations import History
from navigation_opening.hierarchy.contracts import decision_context
from navigation_opening.hierarchy.planners import JsonPlanner
from navigation_opening.tests.test_hierarchy import observation,mission


def packet():
    h=History();obs=observation()
    for i in range(3):h.add(obs,i)
    context=decision_context(mission(),set(),[],2,['nav','stop'],'framework_state')
    return context,h.packet()


class LocalVLMTests(unittest.TestCase):
    def test_payload_contains_bounded_images_and_public_feedback_without_private_fields(self):
        context,frames=packet();context['reference_pose']='hidden'
        context['steps'][0]['private_pose']='hidden'
        frames[-1]['joints']['base']='hidden'
        body=request_body(context,frames,Config())
        content=body['messages'][1]['content']
        self.assertEqual(sum(item['type']=='image_url' for item in content),5)
        self.assertNotIn('hidden',json.dumps(body))
        joint_packets=[json.loads(item['text']) for item in content
                       if item['type']=='text' and item['text'].startswith('{') and 'joints' in item['text']]
        self.assertTrue(joint_packets)
        self.assertTrue(all('base' not in item['joints'] for item in joint_packets))
        self.assertFalse(body['chat_template_kwargs']['enable_thinking'])
        schema=body['response_format']['json_schema']['schema']
        self.assertEqual(schema['properties']['step_id']['enum'],['nav','stop'])
        self.assertFalse(schema['additionalProperties'])

    def test_real_loopback_request_and_strict_choice_parsing(self):
        received=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path,json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                value=dict(model='fixture',choices=[dict(finish_reason='stop',message=dict(content='{"step_id":"nav","target":"door_a"}'))])
                raw=json.dumps(value).encode();self.send_response(200)
                self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            def log_message(self,*args):pass
        server=HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            backend=LocalVLM(Config(base_url=f'http://127.0.0.1:{server.server_port}/v1'))
            choice=JsonPlanner(backend).choose(*packet())
            self.assertEqual(choice.step_id,'nav');self.assertEqual(backend.calls,1)
            self.assertEqual(received[0][0],'/v1/chat/completions')
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_truncated_model_output_and_unavailable_server_fail_without_retry(self):
        context,frames=packet();backend=LocalVLM()
        payload={'choices':[dict(finish_reason='length',message=dict(content='{"step_id"'))]}
        with patch('navigation_opening.hierarchy.local_vlm.urlopen',return_value=io.BytesIO(json.dumps(payload).encode())):
            with self.assertRaises(ValueError):backend(context,frames)
        with patch('navigation_opening.hierarchy.local_vlm.urlopen',side_effect=TimeoutError):
            with self.assertRaises(RuntimeError):backend(context,frames)
        self.assertEqual(backend.calls,2)

    def test_future_images_and_invalid_budgets_are_rejected(self):
        context,frames=packet();frames[-1]['action_count']=3
        with self.assertRaises(ValueError):request_body(context,frames,Config())
        for kwargs in [dict(history_frames=0),dict(timeout_seconds=float('nan')),dict(base_url='file:///tmp')]:
            with self.assertRaises(ValueError):Config(**kwargs)
