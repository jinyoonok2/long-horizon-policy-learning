"""Use the trained coarse phase model without revealing controller answer masks."""
import json
from .contracts import Choice
from .local_vlm import LocalVLM,Config
from .phase_prompt import PHASES,messages,instruction,select_history


class PhaseVLM(LocalVLM):
    def __init__(self,config=Config()):
        if config.history_frames<max(config.history_offsets)+1:
            raise ValueError('History buffer must cover the requested offsets')
        super().__init__(config)

    def __call__(self,context,frames):
        payload=dict(model=self.config.model,temperature=0.,max_tokens=self.config.max_tokens,
            chat_template_kwargs={'enable_thinking':False},
            messages=messages(instruction(context['instruction']),select_history(frames[-self.config.history_frames:],self.config.history_offsets),
                              image_max_side=self.config.image_max_side,wire=True),
            response_format=dict(type='json_schema',json_schema=dict(name='observed_robot_phase',strict=True,
                schema=dict(type='object',properties={'phase':dict(type='string',enum=list(PHASES))},
                            required=['phase'],additionalProperties=False))))
        return self.request(payload)


class PhasePlanner:
    profile='local_observation_phase_vlm'
    model_called=True

    def __init__(self,generate):self.generate=generate;self.calls=0

    def choose(self,context,frames):
        self.calls+=1
        value=json.loads(self.generate(context,frames))
        if not isinstance(value,dict) or set(value)!={'phase'} or value['phase'] not in PHASES:
            raise ValueError('Expected a phase-model JSON response')
        phase=value['phase']
        if phase=='finish':return Choice('finish',context['target'])
        nodes=[node for node in context['steps'] if node['skill']==phase]
        if len(nodes)!=1 or any(node['skill']=='align' for node in context['steps']):
            raise ValueError('The initial phase adapter supports one navigate/open mission; alignment stays internal')
        # Bind to the public task target, without overriding an incorrect phase
        # using the controller's availability/completion signals.
        return Choice(nodes[0]['step_id'],nodes[0]['target'])


def planner(config=Config()):return PhasePlanner(PhaseVLM(config))
