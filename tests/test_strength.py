"""Topology Optimization's strength mode (`engine/fea/strength.py`): MMA finds known optima, the stress constraint's
gradient is exact, the lightest design holds the limit, runs resume exactly, and the node runs it on request."""
import numpy as np
import pytest

from engine import fields as F
from engine.fea import strength as ST
from engine.fea import topology as T
from engine.fea.mma import MMA
from test_fea import _face_id
from test_topology import _cantilever, box, box_step  # noqa: F401  (fixtures)


def test_mma_finds_a_known_optimum():
    # minimize sum(x) with sum(1 / x) <= n / 0.5 (optimum: every x = 0.5), and with a second constraint that holds
    # anyway (x >= 0.2 on average) beside it
    n = 1000
    for m in (1, 2):
        x, opt = np.full(n, 0.9), MMA(n, m, move=0.3)
        for _ in range(40):
            g = [np.sum(1 / x) / (n / 0.5) - 1, 0.2 - x.mean()][:m]
            dg = [-1 / x ** 2 / (n / 0.5), np.full(n, -1.0 / n)][:m]
            x = opt.update(x, x.sum(), np.ones(n), g, dg, 0.01, 1.0)
        assert np.allclose(x, 0.5, atol=1e-3)


def test_mma_resumes_from_its_state():
    n = 200
    rng = np.random.default_rng(0)
    a = rng.uniform(0.5, 1.5, n)
    step = lambda opt, x: opt.update(x, x.sum(), np.ones(n), [np.sum(a / x) / (2 * a.sum()) - 1],
                                     [-a / x ** 2 / (2 * a.sum())], 0.01, 1.0)
    straight, x = MMA(n, 1, move=0.1), np.full(n, 0.9)
    for _ in range(8):
        x = step(straight, x)
    first, y = MMA(n, 1, move=0.1), np.full(n, 0.9)
    for _ in range(5):
        y = step(first, y)
    resumed = MMA.restored({k: np.array(v) for k, v in first.state().items()}, n, 1, np)
    for _ in range(3):
        y = step(resumed, y)
    assert np.array_equal(x, y)
    assert MMA.restored({}, n, 1, np) is None


def test_the_stress_constraints_gradient_matches_central_differences(box, monkeypatch):
    p = _cantilever(box, allow=20.0)
    opt = ST.StrengthOptimizer(p, 20.0)
    opt.solve_tol = 1e-11
    opt.beta = 4.0
    rng = np.random.default_rng(1)
    opt.x = np.where(p.free, rng.uniform(0.3, 0.9, p.grid.shape), opt.x)
    x = opt.x.copy()
    _, dv, gs, dgs, _, _ = opt.evaluate()
    monkeypatch.setattr(ST, "DAMP", 0.0)    # the P-norm's scale held from here, as the gradient takes it
    dg = dgs[0]
    flat = np.abs(dg) * p.free
    picks = list(np.argsort(flat.ravel())[::-1][:3]) + list(rng.choice(np.flatnonzero(flat.ravel() > 0), 3))
    for i in picks:
        idx = np.unravel_index(i, x.shape)
        values = []
        for sign in (1, -1):
            opt.x = x.copy()
            opt.x[idx] += sign * 1e-5
            values.append(opt.evaluate()[2][0])
        fd = (values[0] - values[1]) / 2e-5
        assert dg[idx] == pytest.approx(fd, rel=2e-3, abs=1e-4 * np.abs(dg).max()), idx


def test_the_lightest_design_holds_the_limit_and_a_lower_one_needs_more(box):
    found = {}
    for allow in (20.0, 17.0):
        p = _cantilever(box, allow=allow)
        assert p.target == 1.0     # (Keep % means nothing: the start is the whole design space)
        opt = ST.StrengthOptimizer(p, allow).run()
        assert opt.settled and opt.iteration < ST.MAX_ITERATIONS and not opt.over_limit
        assert opt.records[-1][0] == pytest.approx(allow, rel=0.02)    # the highest element's stress at the limit
        d = opt.density()[np.asarray(p.domain) > 0]
        assert ((d > 0.1) & (d < 0.9)).mean() < 0.15                   # black and white
        found[allow] = opt.history[-1][1]
        state = {k: np.array(v) for k, v in opt.state().items()}
        assert ST.is_strength(state) and "20 MPa" in ST.stress_line(state) if allow == 20.0 else True
    assert found[20.0] < 0.8 and found[17.0] > found[20.0] + 0.05


def test_a_limit_no_shape_holds_settles_and_says_so(box):
    # 12 MPa: the eroded design's outer layer is thinner than the box, so even nearly full the root's elements read
    # 14.4 MPa (written 2026-12-16): the design stops changing over the limit instead of running to Max iterations
    p = _cantilever(box, allow=12.0)
    opt = ST.StrengthOptimizer(p, 12.0).run()
    assert opt.settled and opt.over_limit and opt.history[-1][1] > 0.8
    assert ST.over_limit({k: np.array(v) for k, v in opt.state().items()})


@pytest.mark.parametrize("limits", [{}, {"max_thickness": 4.5}])
def test_a_stopped_strength_run_continues_exactly(box, limits):
    p = _cantilever(box, allow=20.0, **limits)
    straight = ST.StrengthOptimizer(p, 20.0)
    for _ in range(14):
        straight.step()
    first = ST.StrengthOptimizer(p, 20.0)
    for _ in range(9):
        first.step()
    state = {k: np.array(v) for k, v in first.state(stopped=True).items()}   # as saved and loaded
    assert {"mma_low", "lam", "stress_c", "stress_history"} <= set(state)
    resumed = ST.StrengthOptimizer(p, 20.0, state)
    assert resumed.mma.m == (2 if limits else 1)
    for _ in range(5):
        resumed.step()
    assert resumed.iteration == 14 and len(resumed.records) == 14
    assert np.allclose(resumed.x, straight.x, atol=1e-6)


def test_a_coarse_level_hands_a_strength_design_over(box):
    coarse = ST.StrengthOptimizer(_cantilever(box, h=2.0, allow=20.0), 20.0)
    coarse.run(hand_over=2.0)
    fine = ST.StrengthOptimizer(_cantilever(box, allow=20.0), 20.0).take_over(coarse.handover())
    assert fine.beta == 2.0 and fine.iteration == coarse.iteration and len(fine.records) == coarse.iteration
    fine.step()
    assert fine.iteration == coarse.iteration + 1


def test_the_stress_limit_is_in_the_key_and_keep_is_not(box):
    space = F.body_from_mesh(box, 2.0)
    p = _cantilever(box)
    args = lambda keep: (space, p.conditions, p.material, keep, 0.0, 1.0, None, None, "draft")
    plain = T.topology_key(*args(30.0))
    assert plain == T.topology_key(*args(30.0), allow=0.0)            # earlier results stay valid
    strength = T.topology_key(*args(30.0), allow=20.0)
    assert strength != plain and strength == T.topology_key(*args(50.0), allow=20.0, smoothness=1.0, prune=True)
    assert strength != T.topology_key(*args(30.0), allow=25.0)


def test_the_node_optimizes_for_strength(box_step, box, monkeypatch):
    from engine.fea import model
    from engine.graph import Evaluator
    from engine.server import build_run_graph
    monkeypatch.setitem(model.DETAIL, "draft", (3000, 400_000))  # 1 mm elements: a quick test
    link = lambda ref: {"link": ref}
    recipe = {"version": 1, "nodes": {
        "import": {"type": "input.import_step", "inputs": {"path": box_step}},
        "body": {"type": "input.pick_body", "inputs": {"bodies": link("import.bodies")}},
        "pla": {"type": "sim.material", "inputs": {"preset": "PLA"}},
        "fixed": {"type": "sim.fixed", "inputs": {"cad": link("body.body"), "faces": str(_face_id(box, 0, 0.0))}},
        "load": {"type": "sim.load", "inputs": {"cad": link("body.body"), "faces": str(_face_id(box, 0, 30.0)),
                                                "amount": 50.0, "direction": "-Z", "add_to": link("fixed.conditions")}},
        "topo": {"type": "sim.topology", "inputs": {"space": link("body.body"), "material": link("pla.material"),
                                                    "conditions": link("load.conditions"), "skin": 1.0,
                                                    "goal": "strength", "safety": 2.5, "keep": 0.0}},
    }}

    def run(mode, stamp, optimize=None):
        graph, _, _, _ = build_run_graph(recipe, mode, "draft", ["topo"], optimize, stamp)
        events = []
        out = Evaluator(graph, workers=1, log=None, on_event=events.append).run(["topo"])["topo"]
        return events, out

    events, out = run("preview", 0)
    assert out["body"].note.startswith("not optimized")      # (Keep 0 is no error: it means nothing here)
    events, out = run("optimize", 0, optimize="topo")
    texts = [e["text"] for e in events if e["type"] == "message"]
    assert any("stays under 20 MPa" in t for t in texts) and any("highest stress on the elements" in t for t in texts)
    events, out = run("preview", 1)
    note = out["body"].note
    assert "highest stress on the optimizer's elements" in note and "(limit 20)" in note and "safety factor" in note
    assert not note.startswith("stopped")
    assert out["body"].safety is not None
    told = [e for e in events if e["type"] == "finished"]
    assert len(told) == 1 and "Safety factor" in told[0]["text"]          # settled: the card says what to change
