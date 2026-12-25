"""net.py: the engine's 3D trace of a part of flat walls, snapped into the walls: every joint lies in the middle of one wall, or
in the middle of the corner column of two or three, and every member in one wall; a member that changes wall gets a joint in
the corner where it does. No numbers of the bracket in here but its walls (`Wall`s)."""
import pickle
import numpy as np


class Wall:
    def __init__(self, name, axis, side, out, thick, holds):
        self.name, self.k, self.s, self.out, self.T, self.holds = name, axis, side, out, thick, holds
        self.a, self.b = [i for i in range(3) if i != axis]
        self.mid = side * (out - thick / 2)

    def off(self, p):
        """How far p is from the wall's middle plane (inf where the wall does not go)."""
        return abs(p[self.k] - self.mid) if self.holds(p) else np.inf


def tee(L=70.0, H=28.0, T=8.0, Z=-98.0):
    """The bracket's design space: a square tube along x with a leg down z."""
    e = 6.0
    beam = lambda p: abs(p[0]) < L + e and abs(p[1]) < H + e and abs(p[2]) < H + e
    leg = lambda p: abs(p[0]) < H + e and abs(p[1]) < H + e and Z - e < p[2] < -H + 2 * T
    both = lambda p: beam(p) or leg(p)
    return [Wall("y+", 1, 1, H, T, both), Wall("y-", 1, -1, H, T, both), Wall("z+", 2, 1, H, T, beam),
            Wall("z-", 2, -1, H, T, lambda p: beam(p) and abs(p[0]) > H - T - e), Wall("x+", 0, 1, H, T, leg), Wall("x-", 0, -1, H, T, leg)]


def graph(net, eyes, walls, near=5.5, pull=10.0, merge=11.0, snap=True, say=print):
    """nodes: list of dict(p, walls (set of indices), eye (index or None)), members: list of dict(a, b, wall, section)."""
    a, b, br, sec = net["a"], net["b"], net["branch"], net["section"]
    nodes, members = [], []
    for i, (mid, k, r) in enumerate(eyes):
        w = min(range(len(walls)), key=lambda j: walls[j].off(mid) if walls[j].k == k else np.inf)
        nodes.append(dict(p=np.array(mid, float), walls={w}, eye=i, r=r))
    def node(p):
        for i, n in enumerate(nodes):
            if n["eye"] is not None:
                k = walls[min(n["walls"])].k; d = p - n["p"]
                if abs(d[k]) < 7 and np.linalg.norm(np.delete(d, k)) < n["r"] + 6.0:
                    return i
            elif np.linalg.norm(n["raw"] - p) < 0.6:
                return i
        nodes.append(dict(p=p.copy(), raw=p.copy(), walls={j for j, w in enumerate(walls) if w.off(p) <= near}, eye=None))
        return len(nodes) - 1
    for m in np.unique(br):
        o = np.flatnonzero(br == m); path = np.vstack([a[o], b[o[-1]][None]])
        i, j = node(path[0]), node(path[-1])
        if i != j:
            members.append(dict(a=i, b=j, path=path, section=float(np.median(sec[o]))))
    # joints nearer each other than a bar and a bit are one joint
    alive = list(range(len(nodes))); to = {i: i for i in alive}
    while True:
        free = [i for i in range(len(nodes)) if to[i] == i and nodes[i]["eye"] is None]
        near_ = [(np.linalg.norm(nodes[i]["p"] - nodes[j]["p"]), i, j) for q, i in enumerate(free) for j in free[q + 1:]]
        if not near_ or min(near_)[0] >= merge:
            break
        d, i, j = min(near_); say(f"  joints {i} and {j}, {d:.1f} mm apart: one")
        nodes[i]["p"] = (nodes[i]["p"] + nodes[j]["p"]) / 2; nodes[i]["walls"] |= nodes[j]["walls"]
        for q in to:
            if to[q] == j: to[q] = i
    for m in members:
        m["a"], m["b"] = to[m["a"]], to[m["b"]]
    members = [m for m in members if m["a"] != m["b"]]
    # both ends of a member lie in one wall: a joint near a wall is pulled into it, else the member gets a corner joint
    for m in sorted(members, key=lambda m: -m["section"]):
        A, B = nodes[m["a"]], nodes[m["b"]]
        if A["walls"] & B["walls"]:
            continue
        ways = []
        for n, o in ((A, B), (B, A)):
            if n["eye"] is None:
                ways += [(walls[w].off(n["p"]), w, id(n)) for w in o["walls"]]
        best = min(ways, default=(np.inf, 0, 0))
        if best[0] <= pull:
            n = A if id(A) == best[2] else B; n["walls"].add(best[1])
            say(f"  joint at {n['p'].round(1)} pulled {best[0]:.1f} mm into {walls[best[1]].name}")
            continue
        P = m["path"]; P = np.vstack([P[i] + (P[i + 1] - P[i]) * t for i in range(len(P) - 1) for t in np.linspace(0, 1, 40)])
        cost, p, u, v = min((max(walls[u].off(q), walls[v].off(q)), tuple(q), u, v) for q in P for u in A["walls"] for v in B["walls"])
        p = np.array(p)
        same = [i for i, n in enumerate(nodes) if n["eye"] is None and to.get(i, i) == i and {u, v} <= n["walls"] and np.linalg.norm(n["p"] - p) < merge]
        if same:
            c = same[0]
        else:
            nodes.append(dict(p=p, raw=p, walls={u, v}, eye=None)); c = len(nodes) - 1; to[c] = c
        say(f"  member {m['a']}-{m['b']} changes wall ({walls[u].name} to {walls[v].name}) at {p.round(1)}")
        members.append(dict(a=c, b=m["b"], path=None, section=m["section"])); m["b"] = c
    # a joint lies in the middle of its walls (`snap`; else where the optimizer had it, which gives tabs at the corners)
    def middle(n):
        if snap:
            for w in n["walls"]:
                n["p"][walls[w].k] = walls[w].mid
    for n in nodes: middle(n)
    while snap:                                           # (there two joints may have come nearer each other)
        live = sorted({m[q] for m in members for q in "ab"}); free = [i for i in live if nodes[i]["eye"] is None]
        near_ = [(np.linalg.norm(nodes[i]["p"] - nodes[j]["p"]), i, j) for q, i in enumerate(free) for j in free[q + 1:]]
        if not near_ or min(near_)[0] >= merge:
            break
        d, i, j = min(near_); say(f"  joints {i} and {j}, {d:.1f} mm apart in the walls: one")
        nodes[i]["p"] = (nodes[i]["p"] + nodes[j]["p"]) / 2; nodes[i]["walls"] |= nodes[j]["walls"]; middle(nodes[i])
        for m in members:
            for q in "ab":
                if m[q] == j: m[q] = i
        members = [m for m in members if m["a"] != m["b"]]
    # one member between two joints
    seen = {}
    for m in members:
        q = (min(m["a"], m["b"]), max(m["a"], m["b"]))
        if q in seen: seen[q]["section"] = max(seen[q]["section"], m["section"])
        else: seen[q] = m
    members = list(seen.values())
    for m in members:
        common = nodes[m["a"]]["walls"] & nodes[m["b"]]["walls"]; m["walls"] = common
        assert common, (m["a"], m["b"], nodes[m["a"]], nodes[m["b"]])
    used = sorted({m[q] for m in members for q in "ab"} | {i for i, n in enumerate(nodes) if n["eye"] is not None}); new = {o: i for i, o in enumerate(used)}
    for m in members: m["a"], m["b"] = new[m["a"]], new[m["b"]]
    return [nodes[i] for i in used], members


def read(path, follow=False):
    d = pickle.load(open(path, "rb")); eyes = {}
    for kind, load, mid, k, r, lo, hi in d["eyes"]:
        eyes.setdefault(tuple(np.round(mid, 0)), (mid, k, r))
    return d["nets"][follow], list(eyes.values())


if __name__ == "__main__":
    net, eyes = read("brnet.pkl"); W = tee(); N, M = graph(net, eyes, W)
    for i, n in enumerate(N): print(i, n["p"].round(1), sorted(W[w].name for w in n["walls"]), "eye" if n["eye"] is not None else "")
    for m in M: print(m["a"], "-", m["b"], [W[w].name for w in m["walls"]], round(m["section"]), "mm2", round(float(np.linalg.norm(N[m["a"]]["p"] - N[m["b"]]["p"]))), "mm")
