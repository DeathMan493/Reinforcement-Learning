"""Matched-size warehouse scenarios: topology, team size and observation range.

All maps have 7 rows, 9 columns, 12 shelf cells, two goals, and connected roads.
They differ in shelf-goal distances as well as topology; do not attribute every
performance difference to congestion alone. Transfer is a separate held-out map.
"""

from collections import deque

LAYOUTS = {
    "open": ".........\n.x.x.x.x.\n.........\n.x.x.x.x.\n.........\n.x.x.x.x.\n...gg....",
    "aisles": ".........\n.xx.xx...\n.xx.xx...\n.xx.xx...\n.........\n.........\n...gg....",
    "bottleneck": ".........\n.x.....x.\n.x.....x.\nxxxx.xxxx\n.........\n.........\n...gg....",
}
TRANSFER_LAYOUT = ".........\n..x.x.x..\n..x.x.x..\n.........\n..x.x.x..\n..x.x.x..\n...gg...."


def available_layouts():
    """Keep the historical three-map registry unchanged for old protocols/tests."""
    from .warehouse_maps import WAREHOUSE_LAYOUTS

    return LAYOUTS | WAREHOUSE_LAYOUTS


def layout_metadata(layout):
    rows = layout.splitlines()
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Layout must be a nonempty rectangle")
    if any(char not in ".xg" for row in rows for char in row):
        raise ValueError("Only RWARE road, shelf and goal characters are supported")
    height, width = len(rows), len(rows[0])
    roads = {(x, y) for y, row in enumerate(rows) for x, char in enumerate(row) if char != "x"}
    shelves = {(x, y) for y, row in enumerate(rows) for x, char in enumerate(row) if char == "x"}
    goals = {(x, y) for y, row in enumerate(rows) for x, char in enumerate(row) if char == "g"}
    if not goals or len(shelves) <= 4:
        raise ValueError("Layouts require goals and more shelves than curriculum requests")

    def adjacent(cell):
        x, y = cell
        return {(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)}

    reached = {next(iter(roads))}
    queue = deque(reached)
    while queue:
        for neighbor in adjacent(queue.popleft()) & roads - reached:
            reached.add(neighbor)
            queue.append(neighbor)
    if reached != roads or any(not (adjacent(shelf) & roads) for shelf in shelves):
        raise ValueError("Roads must be connected and every shelf reachable from a road")
    return dict(
        width=width,
        height=height,
        shelves=len(shelves),
        goals=len(goals),
        road_cells=len(roads),
        connected_roads=True,
        mean_shelf_goal_manhattan=sum(
            min(abs(x - gx) + abs(y - gy) for gx, gy in goals) for x, y in shelves
        )
        / len(shelves),
    )
