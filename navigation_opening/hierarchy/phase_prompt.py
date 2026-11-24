"""Shared observation-only phase prompt for supervised training and inference."""
import io
import base64
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .observations import CAMERAS,JOINTS

PHASES=("navigate","open","finish")
SYSTEM=("You are the high-level phase recognizer for a mobile robot assigned to a door. "
        "Use its RGB observation history and measured joint state to choose the phase it should execute now. "
        "navigate means travel toward the door; open means manipulate the door; finish means the opening task is complete. "
        "Physical alignment and safety checks are handled by controllers. "
        "Return only JSON with one key, phase, whose value is navigate, open, or finish.")


def instruction(text):
    return text if text.lower().startswith('navigate') else 'Navigate to the target door, then '+text[0].lower()+text[1:]


def answer(phase):
    if phase not in PHASES:raise ValueError("Unknown supervised phase")
    return json.dumps(dict(phase=phase),separators=(",",":"))


def messages(instruction,frames,*,root=None,image_max_side=640,wire=False):
    """Only instruction, public action counts, RGB and non-base joints are read.

    Do not copy available-step masks, previous phase labels, completion flags,
    target body IDs, world poses, scoring, outcomes or training answers here.
    """
    if not frames:raise ValueError("Observation history is empty")
    content=[dict(type="text",text=json.dumps(dict(instruction=instruction)))]
    previous=-1
    for index,frame in enumerate(frames):
        if frame['action_count']<previous:raise ValueError('Observation history is not chronological')
        previous=frame['action_count']
        joints={key:np.asarray(frame['joints'][key],dtype=float).tolist() for key in JOINTS}
        content.append(dict(type='text',text=json.dumps(dict(action_count=frame['action_count'],joints=joints),allow_nan=False)))
        for camera in (CAMERAS if index==len(frames)-1 else CAMERAS[:1]):
            value=frame['cameras'][camera]
            if isinstance(value,str):
                if root is None:raise ValueError('A dataset root is required for image references')
                path=(Path(root)/value).resolve()
                if not path.is_relative_to(Path(root).resolve()):raise ValueError('Image is outside the frozen dataset')
                with Image.open(path) as source:image=source.convert('RGB')
            else:image=Image.fromarray(np.asarray(value,dtype=np.uint8)).convert('RGB')
            image.thumbnail((image_max_side,image_max_side),Image.Resampling.LANCZOS)
            content.append(dict(type='text',text=f"{camera}, action {frame['action_count']}"))
            if wire:
                buffer=io.BytesIO();image.save(buffer,format='PNG')
                content.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode())))
            else:content.append(dict(type='image',image=image))
    return [dict(role='system',content=SYSTEM),dict(role='user',content=content)]


def select_history(frames, offsets=(2,1,0)):
    """Select past observations by action index; never fabricate missing history."""
    if not frames:raise ValueError('Observation history is empty')
    if any(a['action_count']>=b['action_count'] for a,b in zip(frames[:-1],frames[1:])):
        raise ValueError('History action indices must increase')
    selected=[];latest=frames[-1]['action_count']
    for offset in offsets:
        requested=max(0,latest-offset)
        candidates=[f for f in frames if f['action_count']<=requested]
        if not candidates:raise ValueError('History buffer does not contain the requested past observation')
        frame=candidates[-1]
        if not selected or selected[-1]['action_count']!=frame['action_count']:selected.append(frame)
    return selected
