"""Pointing model (decision 9): head-camera image + target text -> image point of the target (door handle or object).

The point feeds MolmoBot (its handle / object point prompt) and, with head depth, the final approach. Labels are
the simulator's object image points recorded in every chain h5 (privileged; used only as training labels).
"""
