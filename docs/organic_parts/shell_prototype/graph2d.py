"""graph2d.py: a wall's members as straight lines between its fixed places (eyes, the plate), off the optimized density."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, cloudpickle
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
sys.path.insert(0, str(ROOT))


def load(path):
    return {k: cloudpickle.loads(x) for k, x in cloudpickle.load(open(path, "rb")).items()}


def wall(st, side, thick=5):
    """The material (nx, nz) within `thick` elements of the design space's front or back face, mean over them."""
    rho, sp = st["density"], st["space"]; ny = rho.shape[1]
    first = np.argmax(sp, axis=1); last = ny - 1 - np.argmax(sp[:, ::-1], axis=1)
    y = np.arange(ny)[None, :, None]
    lo, hi = (first, first + thick) if side == "front" else (last - thick, last)
    m = sp & (y >= lo[:, None]) & (y <= hi[:, None])
    return np.where(m.any(1), (rho * m).sum(1) / np.maximum(m.sum(1), 1), 0.0)


def members(m, h, eyes, plate, reach=7.0, merge=13.0):
    """[(eye, (x, z))]: members from each eye to where they reach the plate's underside or another eye ((x, z) its
    middle), traced through the mask m > 0.5. Joints within `merge` of an eye are the eye."""
    from engine.fea import bars as B
    x = (np.arange(m.shape[0]) + 0.5) * h; z = (np.arange(m.shape[1]) + 0.5) * h
    X, Z = np.meshgrid(x, z, indexing="ij")
    solid = m > 0.5
    disc = [np.hypot(X - a, Z - b) < reach for a, b in eyes]
    solid |= np.any(disc, axis=0)
    top = Z > plate + 0.5 * h
    sk = skeletonize(solid | top)
    anchor = top | np.any(disc, axis=0)
    pos, held, chains = B._chains((sk & ~anchor)[:, None, :], anchor[:, None, :])
    pos = [(np.asarray(p)[[0, 2]] + 0.5) * h if len(p) == 3 else p for p in pos]
    names = []
    for p in pos:                                       # what every joint is: an eye, the plate, or a place of its own
        d = [np.hypot(p[0] - a, p[1] - b) for a, b in eyes]
        names.append(("eye", int(np.argmin(d))) if min(d) < merge + reach * 0 + 4 else ("plate", p[0]) if p[1] > plate - 4 else ("free", tuple(p)))
    out = []
    for a, b, path in chains:
        ends = [names[a], names[b]]
        kinds = {e[0] for e in ends}
        if kinds == {"eye", "plate"}:
            e = next(q for q in ends if q[0] == "eye"); t = next(q for q in ends if q[0] == "plate")
            out.append((e[1], (float(t[1]), plate)))
        elif kinds == {"eye"} and ends[0][1] != ends[1][1]:
            out.append((ends[0][1], tuple(eyes[ends[1][1]])))
        else:
            out.append(("?", ends))
    return out


if __name__ == "__main__":
    EYES = [(21.0, 15.0), (101.5, 26.0), (182.0, 15.0)]
    for name in sys.argv[1:]:
        st = load(name)["state"]; h = float(st["grid"][3])
        for side in ("front", "back"):
            print(name, side)
            for q in members(wall(st, side), h, EYES, 49.0):
                print("   ", q)
