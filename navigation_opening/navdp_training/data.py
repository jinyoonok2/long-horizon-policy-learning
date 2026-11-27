"""Recorded navigation targets, with the existing house split preserved."""
from pathlib import Path
import hashlib, json
import h5py
import numpy as np

PROFILE = 'lrl_navdp_pointgoal_v1'
STRIDE = 5
MEMORY = 8
HORIZON = 24

def decode(value):
    if isinstance(value, np.ndarray): value=value.tobytes()
    if isinstance(value, bytes): value=value.rstrip(b'\0').decode()
    return json.loads(value)

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

def targets(poses, current, end, stride=STRIDE, clip_yaw=False):
    """`clip_yaw` limits yaw increments to the diffusion range (0.25 rad per waypoint) instead of
    rejecting them; translation beyond the range is always rejected."""
    poses=np.asarray(poses,dtype=np.float64)
    if poses.ndim!=2 or poses.shape[1]!=3 or not np.isfinite(poses).all():
        raise ValueError('Finite XY/yaw poses are required')
    if not 0<=current<=end<len(poses): raise ValueError('Invalid navigation boundary')
    origin=poses[current]; angle=origin[2]
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    indices=np.minimum(current+stride*np.arange(1,HORIZON+1),end)
    local=np.zeros((HORIZON,3),dtype=np.float64)
    local[:,:2]=(poses[indices,:2]-origin[:2])@rotation
    # Unwrap the recorded yaw branch before differencing; never interpolate across pi.
    unwrapped=np.unwrap(poses[:,2])
    local[:,2]=unwrapped[indices]-unwrapped[current]
    increments=4*np.diff(np.vstack([np.zeros((1,3)),local]),axis=0)
    if clip_yaw:
        increments[:,2]=np.clip(increments[:,2],-1,1)
        local[:,2]=np.cumsum(increments[:,2])/4
    if np.max(np.abs(increments))>1+1e-5:
        raise ValueError('Waypoint increment exceeds the pretrained diffusion clipping range')
    point=np.r_[((poses[end,:2]-origin[:2])@rotation),0.]
    point=np.clip(point,[-0.,-10.,-10.],[10.,10.,10.])
    history=[current-stride*i for i in reversed(range(MEMORY))]
    return dict(history=history, future=indices.tolist(), goal=point.astype(np.float32),
                actions=increments.astype(np.float32), waypoints=local.astype(np.float32))

def manifest(source, output):
    source=Path(source).resolve(); output=Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    original=json.loads(source.read_text())
    cases=[]; excluded=[]
    for case in original['cases']:
        if not case['eligible']:
            excluded.append(dict(case_id=case['case_id'],reason=case['reason']));continue
        path=Path(case['source_h5']['path'])
        if sha256(path)!=case['source_h5']['sha256']: raise ValueError('Source changed: '+str(path))
        with h5py.File(path,'r') as f:
            t=f['traj_0']; scene=decode(t['obs_scene'][()])
            if scene['policy_dt_ms']!=100.:raise ValueError('Expected the recorded 10 Hz clock')
            poses=np.array([decode(x)['base'] for x in t['obs/agent/qpos'][:case['opening']+1]])
            if poses.shape[1]!=3:raise ValueError('Expected RB-Y1 planar base state')
            samples=sorted(set(range(0,case['opening']+1,STRIDE))|{case['opening']})
            for frame in samples:targets(poses,frame,case['opening'])
            required=('obs/sensor_param/head_camera/cam2world_gl','obs/sensor_param/head_camera/intrinsic_cv')
            if any(key not in t for key in required):raise ValueError('Camera calibration is missing')
        cases.append(dict(case,query_frames=samples,samples=len(samples)))
    houses={split:{c['house'] for c in cases if c['partition']==split} for split in ('train','development')}
    if houses['train']&houses['development']:raise ValueError('House overlap')
    value=dict(profile=PROFILE,source_manifest=str(source),source_sha256=sha256(source),cases=cases,
        excluded_cases=excluded,query_stride_frames=STRIDE,policy_dt_seconds=.1,memory_size=MEMORY,
        prediction_steps=HORIZON,waypoint_interval_seconds=.5,action_encoding='4 * differences of robot-local XY/yaw waypoints',
        pointgoal='recorded navigation-end base position in current robot frame, upstream-clipped',
        goal_provenance='supervised reference goal; perception-based goal estimation is not implemented',
        observation_plan='new matched RGB and metric-depth renders at recorded robot/object/door states',
        source_recordings_modified=False,opening_actions_used=False,
        samples={split:sum(c['samples'] for c in cases if c['partition']==split) for split in houses},
        house_counts={k:len(v) for k,v in houses.items()},ready_for_training=False,
        remaining_gate='matched RGB-D rendering, checkpoint compatibility and measured GPU training smoke')
    output.mkdir(parents=True);(output/'manifest.json').write_text(json.dumps(value,indent=2)+'\n')
    return value
