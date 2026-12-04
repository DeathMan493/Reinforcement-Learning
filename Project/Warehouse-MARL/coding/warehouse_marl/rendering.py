"""Headless warehouse visualization; never feeds global state into an agent."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rware.warehouse import Direction


def render_frame(env, label="", cell_size=38):
    raw = env.raw
    height, width = raw.grid_size
    image = Image.new("RGB", (width * cell_size, height * cell_size + 76), "#f6f8fb")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    for y in range(height):
        for x in range(width):
            x0, y0 = x * cell_size, y * cell_size + 44
            fill = "#e6eaf0" if raw.highways[y, x] else "#ffffff"
            if (x, y) in raw.goals:
                fill = "#b7e4c7"
            draw.rectangle((x0, y0, x0 + cell_size, y0 + cell_size), fill=fill, outline="#cbd2dc")
    requested = {s.id for s in raw.request_queue}
    for shelf in raw.shelfs:
        x, y = shelf.x * cell_size, shelf.y * cell_size + 44
        fill = "#f4b942" if shelf.id in requested else "#a3afbf"
        draw.rounded_rectangle(
            (x + 6, y + 6, x + cell_size - 6, y + cell_size - 6),
            radius=3,
            fill=fill,
            outline="#64748b",
        )
    vectors = {
        Direction.UP: (0, -1),
        Direction.DOWN: (0, 1),
        Direction.LEFT: (-1, 0),
        Direction.RIGHT: (1, 0),
    }
    colors = ("#2457c5", "#a32a63", "#117c6f", "#7444b0")
    for i, agent in enumerate(raw.agents):
        cx, cy = (agent.x + 0.5) * cell_size, (agent.y + 0.5) * cell_size + 44
        r = cell_size * 0.32
        draw.ellipse(
            (cx - r, cy - r, cx + r, cy + r), fill=colors[i % len(colors)], outline="white", width=2
        )
        dx, dy = vectors[agent.dir]
        draw.line((cx, cy, cx + dx * r, cy + dy * r), fill="white", width=3)
        draw.text((cx - r / 2, cy - r / 2), str(i + 1), font=font, fill="white")
    draw.text((7, 5), label[:60], font=font, fill="#172033")
    draw.text(
        (7, 23),
        f"Step {env.elapsed_steps} | deliveries {env.episode_deliveries} | {env.stage}",
        font=font,
        fill="#172033",
    )
    draw.text(
        (7, height * cell_size + 52),
        "Gold: requested shelf | green: delivery goal",
        font=font,
        fill="#172033",
    )
    return np.asarray(image)
