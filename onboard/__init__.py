"""Onboard state of the baseline system (PROJECT_PLAN, "Planned system"): what the robot itself has at run time.

- `setup_map`: the map a home robot builds once during setup (decisions 1-3), with room names and doorways.
- `localization`: the robot's noisy pose in that map (AMCL-level error, decision 3).
- `planner`: A* on the setup map from the noisy pose to a goal region (room-to-room path; NavDP drives locally).

Nothing here is learned. Inputs are realistic information only (DATASET.md, Part 1); the simulator is read
only to build the setup map, which stands in for the robot's own mapping run.
"""
