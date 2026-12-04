"""Warehouse rack blocks, service aisles, cross-aisles and outbound staging lanes.

Uses the aisle/queue convention of the installed RWARE parametric map generator.
These are warehouse-style grid abstractions, not scans of a physical facility.
"""


def warehouse_layout(columns=5, rows=3, block_height=3):
    if columns < 3 or columns % 2 != 1 or rows < 1 or block_height < 1:
        raise ValueError("Use odd columns >= 3 and positive rows/block height")
    height, width = (block_height + 1) * rows + 2, 3 * columns + 1
    goals = {(width // 2 - 1, height - 1), (width // 2, height - 1)}
    layout = []
    for y in range(height):
        line = []
        for x in range(width):
            road = (
                x % 3 == 0
                or y % (block_height + 1) == 0
                or y == height - 1
                or (y > height - (block_height + 3) and x in (width // 2 - 1, width // 2))
            )
            line.append("g" if (x, y) in goals else "." if road else "x")
        layout.append("".join(line))
    return "\n".join(layout)


WAREHOUSE_LAYOUTS = {
    "warehouse_small": warehouse_layout(5, 3, 3),
    "warehouse_medium": warehouse_layout(5, 3, 5),
    "warehouse_large": warehouse_layout(7, 3, 5),
}

# Same dimensions as small, different rack arrangement and staging position.
# Reserved for transfer; never included in the named training-map registry.
WAREHOUSE_HELDOUT = "\n".join(row[::-1] for row in warehouse_layout(5, 3, 3).splitlines()[::-1])
