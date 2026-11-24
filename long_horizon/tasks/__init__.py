"""Task registry. Adding a task means adding one module and listing it here."""
from .nav_open_door import TASK as NAV_OPEN_DOOR

TASKS = {task.name: task for task in (NAV_OPEN_DOOR,)}
