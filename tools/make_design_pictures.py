"""Draws the small pictures of Relief Pattern's designs that the editor's picker shows, from the designs
themselves: frontend/src/assets/designs/<name>.png, shaded from the upper left, gaps see-through.

    python tools/make_design_pictures.py
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import designs as D  # noqa: E402

SIZE = 96
CELLS = {"twill weave": 5.0, "basket weave": 5.0, "plain weave": 3.4, "waves": 2.2, "folds": 2.6, "cubes": 2.4,
         "hemp leaf": 2.0, "petals": 2.0, "star and cross": 1.7,
         "brain coral": 5.0, "fingerprint": 6.0, "sand ripples": 4.5, "cracked earth": 3.2, "hammered": 3.6, "leaf veins": 1.7,
         "crumpled paper": 2.6, "terraces": 8.0, "craters": 2.6, "wood grain": 9.0, "hull panels": 3.6,
         "Penrose tiles": 4.2}       # Spacings across a picture (others: 3)
START = {"wood grain": (6.4, 5.8)}     # where a picture starts in its design, Spacings (others: 0, 0)
DEEP = {"basalt": 0.75, "terraces": 1.5, "crumpled paper": 0.8}      # how high a picture's design is, Spacings (others: 0.3)


def picture(name):
    """RGBA image of one design."""
    design, fine = D.DESIGNS[name], 3
    n, across = SIZE * fine, CELLS.get(name, 3.0)
    axis = (np.arange(n) + 0.5) / n * across
    x, y = np.meshgrid(axis, axis[::-1])
    left, low = START.get(name, (0.0, 0.0))
    drawn = D.Params(design.strand, 0.05, 3)
    if design.prepare is not None:
        drawn.tile, drawn.start, drawn.size = design.prepare(drawn, (0.0, 0.0), (across, across))
    high = np.clip(design.height(x + left, y + low, drawn, np), 0, 1)
    gy, gx = np.gradient(high * DEEP.get(name, 0.3) * n / across)
    light = (0.45 * gx + 0.55 * gy + 0.75) / np.sqrt(1 + gx * gx + gy * gy)      # rows run down the picture
    value = np.clip(0.18 + 0.62 * np.clip(light, 0, 1.2) + 0.30 * high, 0, 1)
    solid = np.ones(high.shape)
    if design.gaps is not None:
        shape, places, cell = design.gaps(design.strand, 1.0)
        for px, py, turn in places if shape.size > 0.1 else []:
            u, v = x - px, y - py
            u, v = u - cell[0] * np.round(u / cell[0]), v - cell[1] * np.round(v / cell[1])
            c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            solid[shape.sdf(u * c + v * s, v * c - u * s) < 0] = 0
    rgba = np.stack([value * 205, value * 215, value * 225, solid * 255], axis=-1)
    return Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").resize((SIZE, SIZE), Image.LANCZOS)


def main():
    folder = ROOT / "frontend" / "src" / "assets" / "designs"
    folder.mkdir(parents=True, exist_ok=True)
    for name in D.DESIGNS:
        path = folder / f"{name}.png"
        picture(name).save(path, optimize=True)
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size} B")


if __name__ == "__main__":
    main()
