"""Pretrained MolmoBot opening. Weights load once; each activation starts fresh."""


class MolmoBotOpening:
    def __init__(self, task, target, checkpoint, seed, *, cache):
        self.task, self.target = task, target
        self.checkpoint, self.seed, self.cache = checkpoint, seed, cache
        self.executor = None

    def activate(self, observation):
        from navigation_opening.native import MolmoBotExecutor
        if "executor" not in self.cache:
            self.cache.update(executor=MolmoBotExecutor(self.task, self.target, self.checkpoint, self.seed), attempts=0)
        self.executor = self.cache["executor"]
        # A retry samples different actions instead of repeating the failure.
        self.executor.seed = self.seed + self.cache["attempts"]
        self.cache["attempts"] += 1
        self.executor.activate(self.target)

    def action(self, observation):
        if self.executor is None:
            raise RuntimeError("Opening not activated")
        return self.executor.action(observation)

    def cancel(self):
        if self.executor is not None and self.executor.policy is not None:
            self.executor.policy.reset()
        self.executor = None
