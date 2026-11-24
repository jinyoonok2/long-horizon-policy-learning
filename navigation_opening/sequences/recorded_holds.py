"""Recover omitted controller holds from the source's unnoised target log."""

import numpy as np


POSITION_TARGET_DIMS = dict(base=3, left_arm=7, right_arm=7, torso=6,
                            left_gripper=1, right_gripper=1)


def restore_holds(commands, target_frames):
    """Fill absent groups only; explicit commands and frame timing stay exact.

    A partial command captures stationary targets at the replayed pose. The
    actions/joint_pos log retains the original unnoised stationary targets.
    Terminal target sentinels leave the original command unchanged.
    """
    result, additions, unavailable = [], [], []
    for index, command in commands:
        if not 0 <= index < len(target_frames):
            raise ValueError("Recorded hold targets do not cover source command frames")
        targets = target_frames[index]
        if not isinstance(targets, dict):
            raise ValueError("Recorded hold targets must be mappings")
        if set(targets)-set(POSITION_TARGET_DIMS):
            raise ValueError("Unexpected controller group in recorded hold targets")
        for group, value in targets.items():
            array = np.asarray(value, dtype=float)
            if array.shape != (POSITION_TARGET_DIMS[group],) or not np.isfinite(array).all():
                raise ValueError(f"Invalid recorded target for {group} at frame {index}")
        supplemented = dict(command)
        groups = sorted(set(targets)-set(command))
        for group in groups:
            supplemented[group] = list(targets[group])
        if groups:
            additions.append(dict(frame=index, groups=groups))
        if not targets:
            unavailable.append(index)
        result.append((index, supplemented))
    return result, dict(profile="explicit_source_commands_with_recorded_holds_v1",
        target_dataset="actions/joint_pos", target_semantics="native resolved unnoised controller targets, including gripper motor commands",
        explicit_source_commands_preserved=True, source_command_timing_preserved=True,
        original_action_noise_recovered=False, supplemented_frames=len(additions),
        supplemented_groups=sum(len(x['groups']) for x in additions), additions=additions,
        unavailable_target_frames=unavailable, unavailable_targets_policy="original_partial_command")
