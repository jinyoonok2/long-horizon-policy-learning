"""Chain template names (no simulator imports, so record tools can use them)."""

DOOR_TEMPLATE = "navigate>open_door>navigate>pick"
# No door stage: start 2-6 m from the object, drive to the approach pose, pick. The door task's door slot
# holds an unused closed door (the task class is shared with the door template).
NAV_PICK_TEMPLATE = "navigate>pick"
# Rows of a door chain that failed at the pick, up to the pick start (chain_data.salvage).
DOOR_NAV_SEGMENT_TEMPLATE = "navigate>open_door>navigate"
