"""Executor factories. Swap a skill implementation here, not in the runtime."""
from .navigate import AStarNavigation
from .open import MolmoBotOpening
from .recover import ReleaseRetreatHome


def door_factories(sim_task, case, checkpoint, home, route=None, *, approach=None):
    navigation_cache, opening_cache = {}, {}
    return dict(
        navigate=lambda: AStarNavigation(sim_task, case["target"],
                                         case["approach_pose"] if approach is None else approach,
                                         route, cache=navigation_cache),
        open=lambda: MolmoBotOpening(sim_task, case["target"], checkpoint, case["seed"], cache=opening_cache),
        recover=lambda: ReleaseRetreatHome(sim_task, home, case["target"]))
