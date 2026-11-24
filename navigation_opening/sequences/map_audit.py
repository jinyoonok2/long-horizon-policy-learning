"""Check existing closed-door maps and candidate sides without executing actions."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import networkx as nx
import numpy as np

from ..missions import digest,save
from ..native import AStarExecutor,base_xyyaw,select_allocated_egl_device,physics_identity,assert_same_physics
from ..start_sampling import live_door_boxes,collision_probe,block_boxes,choose
from ..door_map_audit import door_grids,side,component_report
from .source import read
from .environment import load


def freeze(baseline,output,positive_control_run=None):
    baseline=Path(baseline).resolve();output=Path(output).resolve()
    previous=json.loads((baseline/'plan.json').read_text())
    if len(previous['cases'])!=2 or previous['source_split']!='train':raise ValueError('Expected two-house Train experiment')
    cases=[]
    for original in previous['cases']:
        folder=baseline/'episodes'/original['case_id']/'inputs'
        paths={k:dict(path=str(folder/name),sha256=digest(folder/name)) for k,name in
               (('episode','canonical_episode.json'),('audit','candidate_audit.json'))}
        cases.append(dict(case_id=original['case_id'],source=original['source'],inputs=paths,expected_geometry='excluded',seed=original.get('seed',42)))
    if positive_control_run:
        control_run=Path(positive_control_run).resolve()
        control_plan=json.loads((control_run/'plan.json').read_text())
        if control_plan['upstream']!=previous['upstream']:raise ValueError('Positive control uses different native revisions')
        original=next(c for c in control_plan['cases'] if c['case_id']=='train_000')
        if not json.loads((control_run/'episodes/train_000/result.json').read_text())['full_chain_success']:
            raise ValueError('Expected previously successful Train positive control')
        folder=control_run/'episodes/train_000/inputs'
        paths={k:dict(path=str(folder/name),sha256=digest(folder/name)) for k,name in
               (('episode','canonical_episode.json'),('audit','candidate_audit.json'))}
        cases.append(dict(case_id='control_train_000',source=original['source'],inputs=paths,expected_geometry='accepted',seed=original['seed']))
    output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[2]
    shutil.copytree(root/'navigation_opening',output/'source/navigation_opening',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('MolmoBot','molmospaces'):(output/'source'/name).symlink_to((root/name).resolve(),target_is_directory=True)
    plan=dict(cases=cases,baseline=str(baseline),baseline_plan_sha256=digest(baseline/'plan.json'),
        upstream=previous['upstream'],diagnostic_only=True,physics_actions=0,production_map_verification=True,
        navigation_heading_mode=previous.get('navigation_heading_mode','align_before_translation'),
        source_sha256={str(p.relative_to(output/'source')):digest(p) for p in (output/'source/navigation_opening').rglob('*') if p.is_file()})
    save(output/'plan.json',plan);save(output/'receipt.json',dict(plan_sha256=digest(output/'plan.json')))
    (output/'logs').mkdir();print(json.dumps(dict(run=str(output),cases=len(cases))))


def plot(planner,grids,hinge,handle,goal,candidates,collisions,path,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Affine2D
    # Grid imshow coordinates are (column,row); native map coordinates are (row,column).
    matrix=np.eye(3);matrix[:2,:]=planner.map.map_to_world[:2,[1,0,2]]
    matrix[:2,:2]*=planner.downscale
    points=np.asarray([hinge[:2],handle[:2],goal[:2],*[c['start_xy'] for c in candidates]])
    low=points.min(axis=0)-.8;high=points.max(axis=0)+.8
    fig,axes=plt.subplots(1,3,figsize=(15,6),constrained_layout=True)
    for axis,name in zip(axes,('native','current','radius_padded')):
        axis.imshow(grids[name],origin='lower',cmap='gray',vmin=0,vmax=1,
            extent=[0,grids[name].shape[1],0,grids[name].shape[0]],
            transform=Affine2D(matrix)+axis.transData,interpolation='nearest')
        axis.plot([hinge[0],handle[0]],[hinge[1],handle[1]],'r-',linewidth=3,label='closed door: hinge to handle')
        axis.scatter(points[3:,0],points[3:,1],s=12,color='tab:orange',label='sampled starts')
        axis.scatter(goal[0],goal[1],color='lime',marker='*',s=130,label='opening pose')
        if collisions:
            p=np.asarray(collisions);axis.scatter(p[:,0],p[:,1],s=25,color='cyan',marker='x',label='collision poses')
        if path is not None:axis.plot(path[:,0],path[:,1],color='tab:blue',linewidth=1,label='first original A* path')
        axis.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),title=name.replace('_',' '),xlabel='world x (m)',ylabel='world y (m)')
        axis.set_aspect('equal')
    axes[-1].legend(loc='best',fontsize=7)
    fig.savefig(output,dpi=150);plt.close(fig)


def worker(run,index):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text())
    if digest(run/'plan.json')!=json.loads((run/'receipt.json').read_text())['plan_sha256']:raise ValueError('Audit plan changed')
    for name,sha in plan['source_sha256'].items():
        if digest(run/'source'/name)!=sha:raise ValueError('Audit code changed')
    for name,sha in plan['upstream'].items():
        if subprocess.check_output(['git','-C',str(run/'source'/name),'rev-parse','HEAD'],text=True).strip()!=sha:raise ValueError('Native code changed')
    case=plan['cases'][index];folder=run/'cases'/case['case_id'];folder.mkdir(parents=True,exist_ok=False)
    save(folder/'status.json',dict(state='loading_scene'));sampler=None;started=time.perf_counter()
    try:
        device=(dict(renderer='CPU llvmpipe EGL',egl_device=0) if os.environ.get('PAP_MAP_AUDIT_SOFTWARE')=='1'
                else select_allocated_egl_device())
        for entry in case['inputs'].values():
            if digest(entry['path'])!=entry['sha256']:raise ValueError('Baseline input changed')
        demo=read(case['source']);episode=json.loads(Path(case['inputs']['episode']['path']).read_text())
        audit=json.loads(Path(case['inputs']['audit']['path']).read_text())
        sampler,task,_=load(episode,demo.config,folder/'native')
        before=physics_identity(task);goal=base_xyyaw(task)
        hinge=task.get_door_joint_position();handle=task.get_door_handle_position()
        tangent=np.asarray(handle[:2])-hinge[:2];tangent/=np.linalg.norm(tangent)
        normal=np.array([-tangent[1],tangent[0]])
        goal_side=side(goal,hinge,normal)
        save(folder/'status.json',dict(state='building_maps'))
        planner=AStarExecutor(task,episode['task']['door_body_name'],goal).planner
        boxes=live_door_boxes(task);radius=float(planner.config.agent_radius)
        grids=door_grids(planner,boxes,radius)
        goal_cell=tuple(planner.discretize_location(np.r_[goal[:2],0.]))
        candidates=audit.get('candidates',[]);cells=[tuple(planner.discretize_location(np.r_[c['start_xy'],0.])) for c in candidates]
        maps={};all_candidates=[]
        for c in candidates:
            classification=side(c['start_xy'],hinge,normal)
            all_candidates.append(dict(start_xy=c['start_xy'],**classification,
                opposite_side=bool(goal_side['side'] and classification['side'] and goal_side['side']!=classification['side'])))
        first_path=None
        for name in ('native','current','radius_padded'):
            grid=grids[name];maps[name],_=component_report(grid,goal_cell,cells)
            planner._downscaled_grid=grid.copy();planner._dt=planner._graph=None
            distances=nx.single_source_dijkstra_path_length(planner.graph,goal_cell,cutoff=8.,
                weight=lambda a,b,_:np.linalg.norm(np.asarray(a)-b)*planner.grid_spacing) if goal_cell in planner.graph else {}
            eligible=[(cell,d) for cell,d in distances.items() if d>=3.]
            maps[name]['reachable_grid_nodes_in_3_to_8m_band']=len(eligible)
            maps[name]['maximum_distance_within_8m_search']=float(max(distances.values(),default=0.))
            maps[name]['sampled_starts_reachable']=sum(maps[name]['candidate_reachable'])
            if name=='current' and cells and maps[name]['candidate_reachable'][0]:
                path=planner._compute_plan(cells[0],goal_cell)
                if path is not None:first_path=np.asarray(path)
        free=collision_probe(task);probes=[];poses=[]
        attempts=[t for c in candidates for t in c.get('route_attempts',[c])]
        for t in attempts:
            if 'collision_pose' not in t:continue
            p=t['collision_pose'];cell=tuple(planner.discretize_location(np.r_[p[:2],0.]));is_free=free(p)
            probes.append(dict(pose=p,native_full_robot_free=is_free,contacts=free.last_contacts,
                map_free={k:bool(grids[k][cell]) for k in ('native','current','radius_padded')}))
            poses.append(p)
        # Exercise the production implementation, not only the independent
        # diagnostic grid, and check that impossible cases perform no probes.
        planner._downscaled_grid=grids['native'].copy();planner._dt=planner._graph=None
        clearance=block_boxes(planner,boxes)
        if not np.array_equal(planner.downscaled_grid,grids['radius_padded']):
            raise ValueError('Production door map differs from audited radius-padded map')
        np.savez_compressed(folder/'map_grids.npz',**grids,production=planner.downscaled_grid,
            world_to_map=planner.map.world_to_map,map_to_world=planner.map.map_to_world,
            downscale=planner.downscale,grid_spacing_m=planner.grid_spacing)
        calls=0
        def counted_free(pose):
            nonlocal calls
            calls+=1
            value=free(pose);counted_free.last_contacts=free.last_contacts
            return value
        counted_free.last_contacts=[]
        choice,production_audit=choose(planner,goal,counted_free,seed=case['seed'],
                                      heading_mode=plan['navigation_heading_mode'])
        production=dict(clearance=clearance,audit=production_audit,choice=choice,full_robot_probes=calls,
                        expected_geometry=case['expected_geometry'],
                        passed=(choice is not None) if case['expected_geometry']=='accepted' else
                        (choice is None and production_audit['reason']=='insufficient_reachable_distance' and calls==0))
        assert_same_physics(before,physics_identity(task))
        save(folder/'door_boxes.json',boxes)
        if candidates:plot(planner,grids,hinge,handle,goal,candidates,poses,first_path,folder/'map_comparison.png')
        hinge_joint=task.door_object.joint_ids[task.door_object.get_hinge_joint_index()]
        hinge_address=int(task.env.mj_model.jnt_qposadr[hinge_joint])
        value=dict(case_id=case['case_id'],house=episode['house_index'],target=episode['task']['door_body_name'],
            goal=goal.tolist(),hinge=hinge.tolist(),handle=handle.tolist(),normal=normal.tolist(),goal_side=goal_side,
            door_opening_fraction=float(task.get_door_open_percentage()),agent_radius_m=radius,grid_spacing_m=float(planner.grid_spacing),
            model_default_hinge_angle_rad=float(task.env.mj_model.qpos0[hinge_address]),
            live_hinge_angle_rad=float(task.env.mj_datas[0].qpos[hinge_address]),
            candidates=all_candidates,opposite_side_starts=sum(c['opposite_side'] for c in all_candidates),
            maps=maps,collision_probes=probes,physics_actions=0,physics_state_preserved=True,
            production_verification=production,
            audit_does_not_generate_rollouts=True,elapsed_seconds=time.perf_counter()-started,device=device)
        save(folder/'result.json',value);save(folder/'status.json',dict(state='complete'))
        print(json.dumps({k:v for k,v in value.items() if k not in ('candidates','collision_probes')},indent=2))
    except BaseException as error:
        save(folder/'status.json',dict(state='execution_error',error_type=type(error).__name__,error=str(error)));raise
    finally:
        if sampler is not None:sampler.close()


def report(run):
    run=Path(run).resolve();plan=json.loads((run/'plan.json').read_text());rows=[]
    for case in plan['cases']:
        folder=run/'cases'/case['case_id']
        status=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else dict(state='pending')
        value=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {}
        rows.append(dict(case_id=case['case_id'],house=case['source']['house'],status=status,
            opposite_side_starts=value.get('opposite_side_starts'),maps=value.get('maps'),
            production_verification_passed=value.get('production_verification',{}).get('passed')))
    save(run/'summary.json',dict(diagnostic_only=True,physics_actions=0,cases=rows));print(json.dumps(rows,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze');p.add_argument('--baseline',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--positive-control-run',type=Path)
    for name in ('worker','report'):
        p=sub.add_parser(name);p.add_argument('--run',required=True,type=Path)
        if name=='worker':p.add_argument('--index',required=True,type=int)
    args=parser.parse_args()
    if args.command=='freeze':freeze(args.baseline,args.output,args.positive_control_run)
    elif args.command=='worker':worker(args.run,args.index)
    else:report(args.run)
