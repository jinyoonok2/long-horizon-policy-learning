"""Adapter for already-constructed native MolmoSpaces/MolmoBot policies."""


class NativePolicyExecutor:
    """Reset policy state on activation; never reset the simulator.

    The explicit observation adapter grounds the mission target and constructs
    the native policy input. For opening, its first observation must be the
    reached post-navigation image/point context. This class does not construct
    a scene, map a door to an A* goal or change native action semantics.
    """

    def __init__(self, policy, *, observation_adapter):
        self.policy = policy
        self.observation_adapter = observation_adapter
        self.target = None

    def activate(self, target):
        self.policy.reset()
        self.target = target

    def action(self, observation):
        if self.target is None:
            raise RuntimeError("Activate the executor before requesting an action")
        return self.policy.get_action(self.observation_adapter(observation, self.target))
