"""Post-run scoring, deliberately absent from the supervision runtime."""


def score(result, native_opening_success, opening_fraction):
    claimed = bool(result["model_claimed_complete"])
    executed = result["skill_actions"]["navigate"] > 0 and result["skill_actions"]["open"] > 0
    return dict(model_claimed_complete=claimed, native_opening_success=bool(native_opening_success),
        opening_fraction=float(opening_fraction), false_finish=claimed and not native_opening_success,
        end_to_end_success=bool(claimed and executed and native_opening_success and result["status"]=="claimed_complete"),
        completion_not_claimed=bool(native_opening_success and not claimed),
        ground_truth_role="post_run_scoring_only")
