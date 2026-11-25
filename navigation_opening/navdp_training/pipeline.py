"""Prepare frozen navigation features, measure throughput, then fine-tune NavDP."""
import argparse, json, os, random, shutil, time
from pathlib import Path
import h5py, numpy as np, torch
from .data import decode,targets,sha256
from .model import load,trainable,objective

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def reuse(source,manifest,output):
    """Copy finished case features from an earlier attempt; `prepare` rechecks each identity."""
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=False)
    copied=[]
    for case in manifest['cases']:
        path=source/(case['case_id']+'.h5')
        if path.exists():
            shutil.copyfile(path,output/path.name);copied.append(dict(case_id=case['case_id'],sha256=sha256(path)))
    save(output/'reused.json',dict(source=str(source),cases=copied))
    return len(copied)

def prepare(model,manifest,output):
    from .render import frames
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    records=[];skipped=[];began=time.perf_counter()
    for number,case in enumerate(manifest['cases']):
        path=output/(case['case_id']+'.h5')
        identity=dict(case_id=case['case_id'],source_sha256=case['source_h5']['sha256'],
            manifest_profile=manifest['profile'])
        if path.exists():
            with h5py.File(path,'r') as f:
                if json.loads(f.attrs['identity'])!=identity:raise ValueError('Cached case identity changed')
                if not f.attrs.get('complete',False):raise ValueError('Incomplete case cache; retain it for diagnosis')
                count=len(f['memory'])
        else:
            if sha256(case['source_h5']['path'])!=case['source_h5']['sha256']:raise ValueError('Source hash changed')
            with h5py.File(case['source_h5']['path'],'r') as f:
                poses=np.array([decode(x)['base'] for x in f['traj_0/obs/agent/qpos'][:case['opening']+1]])
            specs=[targets(poses,i,case['opening']) for i in case['query_frames']]
            indices={i for item in specs for i in item['history'] if i>=0}
            try:rgb,depth=frames(case,indices,output/'scene_logs'/case['case_id'])
            except Exception as error:
                # Matched by name: importing the task package here breaks native import order.
                if type(error).__name__!='HouseInvalidForTask':raise
                # Finish the other cases so they can be reused, then refuse to train.
                skipped.append(dict(case_id=case['case_id'],house=case['house'],partition=case['partition'],
                    samples=case['samples'],error=str(error)[:400]))
                save(output/'skipped_scenes.json',skipped)
                print(json.dumps(dict(case=case['case_id'],skipped='uncompilable_scene')),flush=True)
                continue
            memories=[]
            model.eval()
            with torch.inference_mode():
                # Keep memory bounded on smaller GPUs; the learned decoder is not active here.
                for offset in range(0,len(specs),4):
                    batch=specs[offset:offset+4]
                    images=np.array([[rgb[i] if i>=0 else np.zeros((224,224,3),np.float32) for i in item['history']] for item in batch])
                    current_depth=np.array([depth[item['history'][-1]] for item in batch])
                    embedding=model.rgbd_encoder(images,current_depth)
                    if not torch.isfinite(embedding).all():raise RuntimeError('Nonfinite sensor features')
                    memories.append(embedding.cpu().to(torch.float16).numpy())
            with h5py.File(path,'x') as f:
                f.attrs['identity']=json.dumps(identity,sort_keys=True)
                f.create_dataset('memory',data=np.concatenate(memories),compression='lzf',chunks=True)
                f.create_dataset('goal',data=np.stack([item['goal'] for item in specs]))
                f.create_dataset('actions',data=np.stack([item['actions'] for item in specs]))
                f.create_dataset('waypoints',data=np.stack([item['waypoints'] for item in specs]))
                f.create_dataset('source_frame',data=case['query_frames'])
                f.attrs['complete']=True
            count=len(specs)
        records.append(dict(case_id=case['case_id'],house=case['house'],partition=case['partition'],path=str(path),samples=count))
        save(output/'status.json',dict(state='preparing',cases_complete=number+1,cases_total=len(manifest['cases']),elapsed_seconds=time.perf_counter()-began))
        print(json.dumps(dict(case=case['case_id'],prepared=number+1,total=len(manifest['cases']))),flush=True)
    if skipped:raise RuntimeError(f'{len(skipped)} cases have uncompilable scenes; see skipped_scenes.json')
    save(output/'records.json',records)
    save(output/'status.json',dict(state='ready',records=len(records),skipped_scenes=0,
        samples={split:sum(r['samples'] for r in records if r['partition']==split) for split in manifest['samples']},elapsed_seconds=time.perf_counter()-began))
    return records

def batch_data(records,selection,device):
    fields={k:[] for k in ('memory','goal','actions')}
    grouped={}
    for order,(case,index) in enumerate(selection):grouped.setdefault(case,[]).append((order,index))
    output={k:[None]*len(selection) for k in fields}
    for case,items in grouped.items():
        with h5py.File(records[case]['path'],'r') as f:
            for order,index in items:
                for key in output:output[key][order]=f[key][index]
    return [torch.as_tensor(np.stack(output[k]),device=device,dtype=torch.float32) for k in fields]

def evaluate(model,records,selection,device,batch_size=16):
    model.eval();total=0.;seen=0
    generator=torch.Generator(device=device).manual_seed(20261124)
    with torch.inference_mode():
        for start in range(0,len(selection),batch_size):
            batch=selection[start:start+batch_size]
            loss=objective(model,*batch_data(records,batch,device),generator=generator)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite development loss')
            total+=float(loss)*len(batch);seen+=len(batch)
    return dict(examples=seen,diffusion_noise_mse=total/seen,task_success_measured=False)

def train(model,records,output,*,epochs=2,batch_size=16):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    device=model.device;params=trainable(model)
    optimizer=torch.optim.AdamW(params,lr=3e-5,weight_decay=.01)
    indices={split:[(i,j) for i,r in enumerate(records) if r['partition']==split for j in range(r['samples'])] for split in ('train','development')}
    save(output/'base_evaluation.json',evaluate(model,records,indices['development'],device,batch_size))
    began=time.perf_counter();updates=0;times=[];best=float('inf')
    with (output/'training.jsonl').open('x') as log:
        for epoch in range(epochs):
            order=list(indices['train']);random.Random(20261124+epoch).shuffle(order)
            model.train();model.rgbd_encoder.eval();model.pixel_encoder.eval();model.image_encoder.eval()
            for start in range(0,len(order),batch_size):
                tick=time.perf_counter();batch=order[start:start+batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss=objective(model,*batch_data(records,batch,device))
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
                if not torch.isfinite(norm) or float(norm)<=0:raise RuntimeError('Invalid navigation gradient')
                optimizer.step();torch.cuda.synchronize();updates+=1;times.append(time.perf_counter()-tick)
                row=dict(state='training',epoch=epoch+1,epochs=epochs,update=updates,loss=float(loss.detach()),
                    seconds_per_update=times[-1],elapsed_seconds=time.perf_counter()-began)
                log.write(json.dumps(row)+'\n');log.flush();save(output/'status.json',row)
                if updates==20:
                    save(output/'throughput.json',dict(batch_size=batch_size,measured_updates=20,
                        mean_seconds_per_update=float(np.mean(times[5:])),train_samples=len(indices['train']),epochs=epochs))
            checkpoint=output/f'epoch_{epoch+1:02d}.ckpt'
            torch.save(model.state_dict(),checkpoint)
            metrics=evaluate(model,records,indices['development'],device,batch_size)
            save(output/f'epoch_{epoch+1:02d}_evaluation.json',metrics)
            if metrics['diffusion_noise_mse']<best:
                best=metrics['diffusion_noise_mse'];save(output/'selected.json',dict(epoch=epoch+1,checkpoint=str(checkpoint),metrics=metrics))
    save(output/'throughput.json',dict(batch_size=batch_size,measured_updates=updates,
        mean_seconds_per_update=float(np.mean(times[min(5,len(times)-1):])),
        train_samples=len(indices['train']),epochs=epochs))
    save(output/'summary.json',dict(state='complete',epochs=epochs,updates=updates,
        train_samples=len(indices['train']),development_samples=len(indices['development']),
        learned_critic_retrained=False,critic_transfer_unvalidated=True,goal_grounding_implemented=False,
        training_scope='point-goal diffusion action adaptation with frozen RGB-D encoder; recorded reference goals',
        robot_rollouts_executed=False,task_success_measured=False,elapsed_seconds=time.perf_counter()-began))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--model-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--pilot',action='store_true')
    p.add_argument('--pilot-houses',type=int,nargs='*',help='pilot on one case from each of these houses')
    p.add_argument('--reuse-features',type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    if not torch.cuda.is_available():raise RuntimeError('An allocated CUDA GPU is required')
    from ..native import select_allocated_egl_device
    save(args.output/'device.json',select_allocated_egl_device())
    torch.manual_seed(20261124);np.random.seed(20261124)
    data=json.loads(args.manifest.read_text())
    if data['source_sha256']!=sha256(data['source_manifest']):raise ValueError('Source corpus manifest changed')
    if args.pilot:
        chosen=[]
        for house in args.pilot_houses or []:
            chosen.append(next(c for c in data['cases'] if c['house']==house))
        for split,count in ([] if chosen else [('train',3),('development',2)]):
            seen=set()
            for case in data['cases']:
                if case['partition']==split and case['house'] not in seen:
                    chosen.append(case);seen.add(case['house'])
                    if len(seen)==count:break
        data=dict(data,cases=chosen)
        data['samples']={split:sum(c['samples'] for c in data['cases'] if c['partition']==split) for split in ('train','development')}
    save(args.output/'receipt.json',dict(manifest=str(args.manifest),manifest_sha256=sha256(args.manifest),
        pilot=args.pilot,samples=data['samples'],source_modified=False,other_training_jobs_modified=False,
        sensor_profile='rerendered 224-square recorded head mount; BGR/255 and metric depth 0.1-5m',
        goal_assistance='recorded final navigation position; not perception-derived at inference'))
    model,report=load(args.model_root,'cuda:0');save(args.output/'model_compatibility.json',report)
    if args.reuse_features:
        print(json.dumps(dict(reused=reuse(args.reuse_features,data,args.output/'features'))),flush=True)
    records=prepare(model,data,args.output/'features')
    train(model,records,args.output/'training',epochs=2)

if __name__=='__main__':main()
