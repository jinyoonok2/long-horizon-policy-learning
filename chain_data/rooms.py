"""Room geometry of a ProcTHOR house, read from the house JSON next to the scene XML.

Privileged (simulator) information: used by the chain sampler to choose the start room,
the door and the target room, and stored as labels. Never a model input.

MuJoCo world xy equals ProcTHOR (x, z); ``check_frame`` verifies this per house.
"""
import json
from pathlib import Path
import re

import numpy as np

ROOM_WORDS = {"LivingRoom": "living room", "Kitchen": "kitchen", "Bedroom": "bedroom", "Bathroom": "bathroom"}


def house_json_path(model_path) -> Path:
    path = Path(model_path)
    match = re.match(r"((?:train|val|test)_\d+)", path.stem)
    if match is None:
        raise ValueError(f"cannot derive house JSON from {path}")
    return path.with_name(match.group(1) + ".json")


def point_in_polygon(xy, polygon: np.ndarray) -> bool:
    x, y = float(xy[0]), float(xy[1])
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def room_words(room_type: str | None) -> str:
    if room_type is None:
        return "room"
    return ROOM_WORDS.get(room_type, re.sub(r"(?<!^)([A-Z])", r" \1", room_type).lower())


class HouseRooms:
    def __init__(self, model_path, scene_metadata: dict) -> None:
        house = json.loads(house_json_path(model_path).read_text())
        self.rooms = {
            room["id"]: dict(type=room["roomType"],
                             polygon=np.array([[v["x"], v["z"]] for v in room["floorPolygon"]], dtype=float))
            for room in house["rooms"]
        }
        json_doors = {door["id"]: (door.get("room0"), door.get("room1")) for door in house.get("doors", [])}
        # Openings without a leaf (Doorframe_* assets): rooms joined by them are one open area.
        self.openings: list[tuple[str, str]] = [
            (door["room0"], door["room1"]) for door in house.get("doors", [])
            if str(door.get("assetId", "")).startswith("Doorframe") and door.get("room0") != door.get("room1")
            and door.get("room0") in self.rooms and door.get("room1") in self.rooms]
        # Door panel bodies -> the two rooms of their doorway (scene metadata keeps the ProcTHOR id).
        self.door_rooms: dict[str, tuple[str, str]] = {}
        for key, value in (scene_metadata or {}).get("objects", {}).items():
            if "doorway" not in key:
                continue
            pair = json_doors.get(value.get("object_id"))
            if pair is None:
                continue
            for body in value.get("name_map", {}).get("bodies", {}):
                self.door_rooms[body] = pair

    def room_at(self, xy) -> str | None:
        for room_id, room in self.rooms.items():
            if point_in_polygon(xy, room["polygon"]):
                return room_id
        return None

    def room_type(self, room_id: str | None) -> str | None:
        return None if room_id is None else self.rooms[room_id]["type"]

    def open_area(self, room_id: str) -> set[str]:
        """``room_id`` and every room reachable from it through openings without a leaf."""
        area, stack = {room_id}, [room_id]
        while stack:
            room = stack.pop()
            for a, b in self.openings:
                for here, there in ((a, b), (b, a)):
                    if here == room and there not in area:
                        area.add(there)
                        stack.append(there)
        return area

    def door_pair(self, door_body_name: str) -> tuple[str, str] | None:
        """The two distinct house rooms a door connects (None for exterior or unknown doors)."""
        pair = self.door_rooms.get(door_body_name)
        if pair is None or pair[0] == pair[1] or pair[0] not in self.rooms or pair[1] not in self.rooms:
            return None
        return pair

    def check_frame(self, door_positions: dict[str, np.ndarray], tolerance: float = 0.3) -> dict:
        """Each door should lie on the boundary of both its rooms: within ``tolerance`` of each polygon."""

        def distance_to_polygon(xy, polygon):
            best = np.inf
            for i in range(len(polygon)):
                a, b = polygon[i], polygon[(i + 1) % len(polygon)]
                ab = b - a
                t = np.clip(np.dot(xy - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0)
                best = min(best, float(np.linalg.norm(xy - (a + t * ab))))
            return best

        checked, consistent = 0, 0
        for name, position in door_positions.items():
            pair = self.door_pair(name)
            if pair is None:
                continue
            checked += 1
            consistent += all(distance_to_polygon(np.asarray(position[:2]), self.rooms[r]["polygon"]) < tolerance
                              for r in pair)
        return dict(doors_checked=checked, doors_consistent=consistent)
