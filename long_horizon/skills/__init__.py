"""Executor factories. Swap a skill implementation here, not in the runtime."""
from .navigate import AStarNavigation, NavDPNavigation
from .open import MolmoBotOpening
from .recover import ReleaseRetreatHome


def door_factories(sim_task, case, checkpoint, home, route=None, *, approach=None, navigation=None):
    """`navigation`: None for assisted A*, or dict(model=..., zone=..., cache=...) for NavDP."""
    navigation_cache, opening_cache = {}, {}
    goal = case["approach_pose"] if approach is None else approach
    if navigation is None:
        navigate = lambda: AStarNavigation(sim_task, case["target"], goal, route, cache=navigation_cache)
    else:
        navigate = lambda: NavDPNavigation(sim_task, case["target"], goal, navigation["model"],
                                           zone=navigation["zone"], align=navigation.get("align", True),
                                           cache=navigation["cache"])
    return dict(
        navigate=navigate,
        open=lambda: MolmoBotOpening(sim_task, case["target"], checkpoint, case["seed"], cache=opening_cache),
        recover=lambda: ReleaseRetreatHome(sim_task, home, case["target"]))
