"""NavDP point-goal data from PAP long-horizon episodes, rendered with the evaluation camera.

Each assisted-A* navigation leg that reached its commanded goal becomes one case. Samples are
taken every 0.5 s along the leg; the point goal is the leg's final base pose (in offset episodes
that is the deliberately wrong pose the leg was sent to). Memory before the leg start is zero, as
when the rollout driver starts a leg. Frames are rendered at the recorded robot and door state
with the same camera and preprocessing as `long_horizon.evaluation.navigation.NavDPDriver`.

Houses follow the dataset split: `train` and `new_train` train, `calibration` selects the epoch,
and `development` houses (the rollout evaluation) are refused.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from .data import MEMORY, STRIDE, sha256, targets

PROFILE = 'pap_navdp_pointgoal_v1'
ROLE = {'train': 'train', 'new_train': 'train', 'calibration': 'development'}
GROUPS = ('base', 'head', 'torso', 'left_arm', 'right_arm', 'left_gripper', 'right_gripper')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def legs(rows):
    """Truth row k records the skill of action k-1, so a leg runs from the row before its first
    navigate row to its last navigate row. Only legs that ended at their goal are kept."""
    skills = [r['skill'] for r in rows]
    found, i = [], 0
    while i < len(skills):
        if skills[i] != 'navigate':
            i += 1
            continue
        j = i
        while j + 1 < len(skills) and skills[j + 1] == 'navigate':
            j += 1
        start, end = max(i - 1, 0), j
        found.append(dict(start=start, end=end, arrived=bool(rows[end]['at_goal'] or rows[end]['ready'])))
        i = j + 1
    return found


def manifest(dataset, output, exclude_houses):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    split = json.loads((dataset / 'split.json').read_text())
    role = {h: ROLE.get(k) for k, v in split['pap'].items() if isinstance(v, list) for h in v}
    excluded = set(exclude_houses)
    cases, dropped, moving, speeds, clipped = [], [], {'train': [], 'development': []}, [], []
    for episode in sorted(p for p in (dataset / 'episodes').glob('*/*') if (p / 'receipt.json').is_file()):
        receipt = json.loads((episode / 'receipt.json').read_text())
        house = receipt['house']
        if house in excluded or role.get(house) is None:
            if house in excluded and role.get(house) is not None:
                raise ValueError(f'Evaluation house {house} is in a training role')
            dropped.append(dict(episode=str(episode), reason='house not in train or calibration'))
            continue
        rows = [json.loads(line) for line in (episode / 'privileged/truth.jsonl').read_text().splitlines()]
        poses = np.array([r['base'] for r in rows], dtype=np.float64)
        for number, leg in enumerate(legs(rows)):
            name = f"{episode.parent.name}_{episode.name}_leg{number}"
            if not leg['arrived'] or leg['end'] - leg['start'] < STRIDE:
                dropped.append(dict(case_id=name, reason='did not reach its goal' if not leg['arrived'] else 'shorter than one waypoint'))
                continue
            local = poses[leg['start']:leg['end'] + 1]
            end = len(local) - 1
            frames = list(range(0, end, STRIDE))
            for frame in frames:
                row = targets(local, frame, end, clip_yaw=True)
                moving[role[house]].append(float(np.linalg.norm(row['waypoints'][-1, :2])) >= .5)
                yaw = np.unwrap(local[:, 2])
                steps = np.minimum(frame + STRIDE * np.arange(1, 25), end)
                clipped.append(bool(np.any(np.abs(np.diff(np.r_[yaw[frame], yaw[steps]])) > .25 + 1e-6)))
            path = float(np.linalg.norm(np.diff(local[:, :2], axis=0), axis=1).sum())
            speeds.append(path / (end * .1))
            cases.append(dict(case_id=name, episode=str(episode), case_path=receipt['case_path'], house=house,
                              partition=role[house], kind=episode.parent.name, rows=[leg['start'], leg['end']],
                              query_frames=frames, samples=len(frames),
                              sensors_sha256=sha256(episode / 'steps/sensors.h5')))
    houses = {p: {c['house'] for c in cases if c['partition'] == p} for p in ('train', 'development')}
    if houses['train'] & houses['development']:
        raise ValueError('House overlap between training and selection')
    distribution = dict(
        legs={p: sum(c['partition'] == p for c in cases) for p in houses},
        samples={p: sum(c['samples'] for c in cases if c['partition'] == p) for p in houses},
        houses={p: len(v) for p, v in houses.items()},
        median_leg_speed_mps=float(np.median(speeds)),
        moving_fraction={p: float(np.mean(v)) for p, v in moving.items()},
        yaw_clipped_sample_fraction=float(np.mean(clipped)),
        dropped=len(dropped))
    # The LRL fine-tune collapsed on data where 83% of targets moved < 0.5 m; refuse such data here.
    gates = dict(median_leg_speed_above_0_1=distribution['median_leg_speed_mps'] > .1,
                 most_train_targets_move=distribution['moving_fraction']['train'] > .5,
                 evaluation_houses_absent=not (houses['train'] | houses['development']) & excluded)
    value = dict(profile=PROFILE, dataset=str(dataset), split_sha256=sha256(dataset / 'split.json'),
                 query_stride_frames=STRIDE, memory_size=MEMORY, policy_dt_seconds=.1, waypoint_interval_seconds=.5,
                 yaw='increments clipped to the diffusion range (0.25 rad per waypoint)',
                 pointgoal='leg final base pose in the current robot frame, upstream-clipped',
                 camera='navdp_head, training-matched fov 138.3, square 224, BGR/255, depth 0.1-5 m',
                 excluded_houses=sorted(excluded), distribution=distribution, gates=gates,
                 cases=cases, dropped=dropped, samples=distribution['samples'])
    output.mkdir(parents=True)
    save(output / 'manifest.json', value)
    if not all(gates.values()):
        raise ValueError('Data gates failed: ' + json.dumps(gates))
    return value


def series(handle, group, rows):
    index = handle[f'qpos.{group}/index_0'][:]
    values = handle[f'qpos.{group}/value_0'][:]
    position = {int(k): n for n, k in enumerate(index)}
    return {r: values[position[r]] for r in rows}


def render_group(case_path, items, model, output):
    """Load one start once and render every leg recorded from it."""
    import h5py
    import mujoco
    import torch
    from molmo_spaces.env.data_views import Door
    from navigation_opening.missions import load
    from navigation_opening.native import base_xyyaw, load_native_task
    from long_horizon.evaluation.navigation import NavDPDriver
    case, episode_path = load(Path(case_path))
    sampler = None
    try:
        sampler, sim, _ = load_native_task(case, episode_path, output / 'scene_logs' / Path(case_path).parent.parent.name, 2)
        driver = NavDPDriver(sim, model, case['approach_pose'], .5)
        env = sim.env
        door = Door(case['target'], env.current_data)
        hinge = door.get_hinge_joint_index()
        view = env.robots[0].robot_view
        for item in items:
            path = output / (item['case_id'] + '.h5')
            if path.exists():
                with h5py.File(path, 'r') as f:
                    if f.attrs.get('complete', False):
                        continue
                raise ValueError('Incomplete case cache; retain it for diagnosis: ' + str(path))
            episode = Path(item['episode'])
            if sha256(episode / 'steps/sensors.h5') != item['sensors_sha256']:
                raise ValueError('Recorded sensors changed: ' + str(episode))
            rows = [json.loads(line) for line in (episode / 'privileged/truth.jsonl').read_text().splitlines()]
            first, last = item['rows']
            local = np.array([r['base'] for r in rows[first:last + 1]], dtype=np.float64)
            end = len(local) - 1
            specs = [targets(local, frame, end, clip_yaw=True) for frame in item['query_frames']]
            needed = sorted({i for s in specs for i in s['history'] if i >= 0})
            with h5py.File(episode / 'steps/sensors.h5', 'r') as f:
                state = {g: series(f, g, [first + i for i in needed]) for g in GROUPS}
                angle = series_door(f, [first + i for i in needed])
            images, depths = {}, {}
            for i in needed:
                view.set_qpos_dict({g: np.asarray(state[g][first + i], dtype=np.float64) for g in GROUPS})
                door.set_joint_position(hinge, float(angle[first + i]))
                mujoco.mj_forward(env.mj_model, env.current_data)
                if np.abs(base_xyyaw(sim)[:2] - local[i, :2]).max() > 1e-3:
                    raise RuntimeError('Rendered base differs from the recorded pose')
                image, depth = driver.frame()
                if not np.any(image) or np.mean(depth > 0) < .01:
                    raise ValueError('Invalid render at row %d of %s' % (first + i, episode))
                images[i], depths[i] = image, depth
            memories = []
            with torch.inference_mode():
                for offset in range(0, len(specs), 8):
                    batch = specs[offset:offset + 8]
                    history = np.array([[images[i] if i >= 0 else np.zeros((224, 224, 3), np.float32) for i in s['history']] for s in batch])
                    current = np.array([depths[s['history'][-1]] for s in batch])
                    embedding = model.rgbd_encoder(history, current)
                    if not torch.isfinite(embedding).all():
                        raise RuntimeError('Nonfinite sensor features')
                    memories.append(embedding.cpu().to(torch.float16).numpy())
            identity = dict(case_id=item['case_id'], sensors_sha256=item['sensors_sha256'], manifest_profile=PROFILE)
            with h5py.File(path, 'x') as f:
                f.attrs['identity'] = json.dumps(identity, sort_keys=True)
                f.create_dataset('memory', data=np.concatenate(memories), compression='lzf', chunks=True)
                f.create_dataset('goal', data=np.stack([s['goal'] for s in specs]))
                f.create_dataset('actions', data=np.stack([s['actions'] for s in specs]))
                f.create_dataset('waypoints', data=np.stack([s['waypoints'] for s in specs]))
                f.create_dataset('source_frame', data=np.asarray(item['query_frames']) + first)
                f.attrs['complete'] = True
            print(json.dumps(dict(case=item['case_id'], samples=len(specs))), flush=True)
    finally:
        if sampler is not None:
            sampler.close()


def series_door(handle, rows):
    index = handle['door_state.joint_angle/index_0'][:]
    values = handle['door_state.joint_angle/value_0'][:, 0]
    position = {int(k): n for n, k in enumerate(index)}
    return {r: values[position[r]] for r in rows}


def groups(data):
    found = {}
    for item in data['cases']:
        found.setdefault(item['case_path'], []).append(item)
    return sorted(found.items())


def render(args):
    import torch
    from .model import load as load_model
    from navigation_opening.native import select_allocated_egl_device
    data = json.loads(args.manifest.read_text())
    chosen = groups(data)[args.task::args.tasks]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    device = select_allocated_egl_device()
    model, _ = load_model(args.model_root, 'cuda:0')
    model.eval()
    status = output / 'tasks' / f'{args.task:03d}.json'
    began, failed = time.perf_counter(), []
    for number, (case_path, items) in enumerate(chosen):
        try:
            render_group(case_path, items, model, output)
        except Exception as error:
            # Matched by name: importing the task package here breaks native import order.
            if type(error).__name__ not in ('HouseInvalidForTask', 'RuntimeError'):
                raise
            failed.append(dict(case_path=case_path, legs=[i['case_id'] for i in items], error=f'{type(error).__name__}: {error}'[:400]))
        save(status, dict(state='rendering', groups_done=number + 1, groups=len(chosen), failed=failed,
                          device=device, elapsed_seconds=time.perf_counter() - began))
    save(status, dict(state='complete', groups=len(chosen), failed=failed, device=device,
                      elapsed_seconds=time.perf_counter() - began))


def records(data, features, allowed_missing=0):
    import h5py
    found, missing = [], []
    for item in data['cases']:
        path = features / (item['case_id'] + '.h5')
        if not path.is_file():
            missing.append(item['case_id'])
            continue
        with h5py.File(path, 'r') as f:
            identity = json.loads(f.attrs['identity'])
            if identity != dict(case_id=item['case_id'], sensors_sha256=item['sensors_sha256'], manifest_profile=PROFILE):
                raise ValueError('Cached case identity changed: ' + item['case_id'])
            if not f.attrs.get('complete', False) or len(f['memory']) != item['samples']:
                raise ValueError('Incomplete case: ' + item['case_id'])
        found.append(dict(case_id=item['case_id'], house=item['house'], partition=item['partition'], path=str(path), samples=item['samples']))
    if len(missing) > allowed_missing:
        raise RuntimeError(f'{len(missing)} legs have no features (allowed {allowed_missing})')
    return found, missing


def sample(model, memory, goal, generator, samples=16):
    """`predict_pointgoal_action` from stored sensor features: (best trajectory, all trajectories)."""
    import torch
    embed = torch.repeat_interleave(memory, samples, dim=0)
    goal_embed = torch.repeat_interleave(model.point_encoder(goal).unsqueeze(1), samples, dim=0)
    action = torch.randn((len(embed), model.predict_size, 3), device=memory.device, generator=generator)
    model.noise_scheduler.set_timesteps(model.noise_scheduler.config.num_train_timesteps)
    for k in model.noise_scheduler.timesteps[:]:
        noise = model.predict_noise(action, k.unsqueeze(0), goal_embed, embed)
        action = model.noise_scheduler.step(model_output=noise, timestep=k, sample=action).prev_sample
    critic = model.predict_critic(action, embed).reshape(len(memory), samples)
    trajectory = torch.cumsum(action / 4.0, dim=1).reshape(len(memory), samples, model.predict_size, 3)
    length = trajectory[:, :, -1, :2].norm(dim=-1)
    trajectory[length < .5] = trajectory[length < .5] * torch.tensor([[[0, 0, 1.]]], device=memory.device)
    best = trajectory[torch.arange(len(memory)), critic.argmax(dim=1)]
    return best, trajectory


def check(model, found, device, limit=600):
    """Rollout proxy on held-out legs: is the chosen trajectory moving where the recording moved?"""
    import h5py
    import torch
    rng = np.random.default_rng(20261127)
    pool = [(r, j) for r in found if r['partition'] == 'development' for j in range(r['samples'])]
    chosen = [pool[i] for i in sorted(rng.choice(len(pool), size=min(limit, len(pool)), replace=False))]
    generator = torch.Generator(device=device).manual_seed(20261127)
    rows = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(chosen), 16):
            batch = chosen[start:start + 16]
            memory, goal, waypoints = [], [], []
            for record, j in batch:
                with h5py.File(record['path'], 'r') as f:
                    memory.append(f['memory'][j]); goal.append(f['goal'][j]); waypoints.append(f['waypoints'][j])
            memory = torch.as_tensor(np.stack(memory), device=device, dtype=torch.float32)
            goal = torch.as_tensor(np.stack(goal), device=device, dtype=torch.float32)
            best, _ = sample(model, memory, goal, generator)
            best = best.cpu().numpy()
            for b, w in zip(best, np.stack(waypoints)):
                rows.append(dict(first_error=float(np.linalg.norm(b[0, :2] - w[0, :2])),
                                 first_step=float(np.linalg.norm(b[0, :2])), recorded_first_step=float(np.linalg.norm(w[0, :2])),
                                 still=bool(np.linalg.norm(b[-1, :2]) < .5), recorded_still=bool(np.linalg.norm(w[-1, :2]) < .5),
                                 heading_agree=bool(np.dot(b[0, :2], w[0, :2]) > 0) if np.linalg.norm(w[0, :2]) > .02 else None))
    agree = [r['heading_agree'] for r in rows if r['heading_agree'] is not None]
    return dict(samples=len(rows), first_waypoint_error_m=float(np.mean([r['first_error'] for r in rows])),
                first_step_m=float(np.mean([r['first_step'] for r in rows])),
                recorded_first_step_m=float(np.mean([r['recorded_first_step'] for r in rows])),
                rotation_only_fraction=float(np.mean([r['still'] for r in rows])),
                recorded_rotation_only_fraction=float(np.mean([r['recorded_still'] for r in rows])),
                heading_agreement=float(np.mean(agree)) if agree else None)


def train(args):
    import copy
    import random
    import torch
    from .model import load as load_model, objective, trainable
    from .pipeline import batch_data, evaluate
    data = json.loads(args.manifest.read_text())
    found, missing = records(data, args.features, args.allowed_missing)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261127)
    model, report = load_model(args.model_root, 'cuda:0')
    device = model.device
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    save(output / 'receipt.json', dict(manifest=str(args.manifest), manifest_sha256=sha256(args.manifest),
                                       features=str(args.features), missing_legs=missing, model=report,
                                       learning_rate=args.lr, epochs=args.epochs, batch_size=16,
                                       critic_preservation=f'MSE to the frozen pretrained critic on recorded and noised actions, weight {args.critic_weight}'))
    indices = {split: [(i, j) for i, r in enumerate(found) if r['partition'] == split for j in range(r['samples'])]
               for split in ('train', 'development')}
    save(output / 'pretrained_check.json', check(model, found, device))
    save(output / 'pretrained_evaluation.json', evaluate(model, found, indices['development'], device))
    params = trainable(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    began, updates = time.perf_counter(), 0
    with (output / 'training.jsonl').open('x') as log:
        for epoch in range(args.epochs):
            order = list(indices['train'])
            random.Random(20261127 + epoch).shuffle(order)
            model.train(); model.rgbd_encoder.eval(); model.pixel_encoder.eval(); model.image_encoder.eval()
            for start in range(0, len(order), 16):
                memory, goal, actions = batch_data(found, order[start:start + 16], device)
                optimizer.zero_grad(set_to_none=True)
                diffusion = objective(model, memory, goal, actions)
                # The critic shares the decoder; keep its ranking of trajectories close to the pretrained one.
                probe = torch.cat([actions, (actions + .3 * torch.randn_like(actions)).clamp(-1, 1)])
                twice = torch.cat([memory, memory])
                with torch.no_grad():
                    reference = teacher.predict_critic(probe, twice)
                critic = torch.nn.functional.mse_loss(model.predict_critic(probe, twice), reference)
                loss = diffusion + args.critic_weight * critic
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.)
                optimizer.step()
                updates += 1
                if updates % 25 == 0:
                    row = dict(epoch=epoch + 1, update=updates, diffusion=float(diffusion), critic=float(critic),
                               elapsed_seconds=time.perf_counter() - began)
                    log.write(json.dumps(row) + '\n'); log.flush(); save(output / 'status.json', row)
            checkpoint = output / f'epoch_{epoch + 1:02d}.ckpt'
            torch.save(model.state_dict(), checkpoint)
            save(output / f'epoch_{epoch + 1:02d}_evaluation.json',
                 dict(evaluate(model, found, indices['development'], device), check=check(model, found, device)))
    results = {e: json.loads((output / f'epoch_{e:02d}_evaluation.json').read_text()) for e in range(1, args.epochs + 1)}
    best = min(results, key=lambda e: results[e]['diffusion_noise_mse'])
    save(output / 'selected.json', dict(epoch=best, checkpoint=str(output / f'epoch_{best:02d}.ckpt'), rule='lowest calibration diffusion loss',
                                        metrics=results[best]))
    save(output / 'summary.json', dict(state='complete', updates=updates, train_samples=len(indices['train']),
                                       selection_samples=len(indices['development']), elapsed_seconds=time.perf_counter() - began))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    m = sub.add_parser('manifest')
    m.add_argument('--dataset', type=Path, required=True)
    m.add_argument('--output', type=Path, required=True)
    m.add_argument('--exclude-houses', type=int, nargs='*', default=[])
    r = sub.add_parser('render')
    r.add_argument('--manifest', type=Path, required=True)
    r.add_argument('--model-root', type=Path, required=True)
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--task', type=int, default=0)
    r.add_argument('--tasks', type=int, default=1)
    t = sub.add_parser('train')
    t.add_argument('--manifest', type=Path, required=True)
    t.add_argument('--features', type=Path, required=True)
    t.add_argument('--model-root', type=Path, required=True)
    t.add_argument('--output', type=Path, required=True)
    t.add_argument('--epochs', type=int, default=2)
    t.add_argument('--lr', type=float, default=3e-5)
    t.add_argument('--critic-weight', type=float, default=1.)
    t.add_argument('--allowed-missing', type=int, default=0)
    a = p.parse_args()
    if a.stage == 'manifest':
        value = manifest(a.dataset, a.output, a.exclude_houses)
        print(json.dumps(dict(distribution=value['distribution'], gates=value['gates'])))
    elif a.stage == 'render':
        render(a)
    else:
        train(a)


if __name__ == '__main__':
    main()
