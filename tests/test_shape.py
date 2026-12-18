"""Shape optimization of a finished part's stress (`engine/fea/shape.py`, Topology Optimization's Shape optimization):
the move is a smooth field that is 0 where nothing moved, out where the stress is over the limit, in where a member is
quiet all round (only with lighten, only while the part is safer than asked), never by supports and loads."""
from types import SimpleNamespace

import numpy as np
import pytest

from engine import fields as F
from engine.fea import shape as SH
from engine.grid import Grid


def test_sampled_values_keep_the_edges_value_beyond_their_samples():
    values = np.zeros((8, 8, 8), np.float32)
    values[3:5, 3:5, 3:5] = 0.6   # (the spline at the samples' edge reads the outer three: shape.EDGE)
    f = F.sampled_values(values, (0.0, 0.0, 0.0), 1.0)
    assert f.range == (0.0, pytest.approx(0.6)) and f.bounds is None
    grid = Grid.block((-5.0, -5.0, -5.0), 1.0, (0, 0, 0), (18, 18, 18))
    out = F.Context(grid).eval_full(f)
    assert float(np.abs(out[:4]).max()) == 0.0 and float(np.abs(out[-4:]).max()) == 0.0   # (no distance added)
    assert 0.2 < F.sample(f, (3.5, 3.5, 3.5)) <= 0.6
    # a body offset by it grows its bounds by its largest value
    body = F.box((3.5, 3.5, 3.5), (4.0, 4.0, 4.0))
    moved = body - f
    assert np.allclose(moved.bounds[1] - body.bounds[1], 0.6, atol=1e-6)


def _square(lo, hi):
    """Two triangles of a square face at x = lo[0] (y, z from lo to hi)."""
    x, (y0, z0), (y1, z1) = lo[0], lo[1:], hi[1:]
    a, b, c, d = (x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)
    return np.array([[a, b, c], [a, c, d]], dtype=np.float64)


def _bar(stress, peak=None):
    """A 6 x 6 mm bar along x in a 40 x 10 x 10 mm design space, held at x = 0 and loaded at x = 40, with an
    analysis whose stress is `stress(x, y, z)` (MPa; allowed 100) and whose report puts its peak at `peak`."""
    space = F.box((20.0, 5.0, 5.0), (40.0, 10.0, 10.0))
    pre = F.box((20.0, 5.0, 5.0), (44.0, 6.0, 6.0))   # (the members run on past the design space, as `_result`'s)
    rebuild = lambda move: F.intersect(space, pre - move)
    body = rebuild(0.0)
    conditions = [SimpleNamespace(kind="fixed", triangles=_square((0.0, 2.0, 2.0), (0.0, 8.0, 8.0))),
                  SimpleNamespace(kind="load", triangles=_square((40.0, 2.0, 2.0), (40.0, 8.0, 8.0)))]
    field = F.Field(lambda ctx: stress(ctx.axis(0), ctx.axis(1), ctx.axis(2)).astype(np.float32), "stress-test")
    at, top = peak if peak is not None else ((0.0, 0.0, 0.0), 0.0)
    analysis = SimpleNamespace(fields={"stress": field}, report={"max_away_at": at, "max_away": top})
    return space, pre, rebuild, body, conditions, analysis


def _fit(lighten, stress, peak=None):
    space, pre, rebuild, body, conditions, analysis = _bar(stress, peak)
    fit = SH.Fit(body, pre, rebuild, space, None, None, conditions, h=1.0, allowed=100.0, target=2.0,
                 lighten=lighten, thinnest=2.0, reach=1.0)
    return fit, analysis


def _at(fit, values, point):
    index = np.rint((np.asarray(point) - fit.grid.base) / fit.voxel).astype(int)
    return float(values[tuple(index)])


def test_a_peak_moves_the_surface_out_round_it_and_nowhere_else():
    hot = (20.0, 5.0, 8.0)   # on the bar's top face, in the middle
    stress = lambda x, y, z: 50.0 + 150.0 * np.exp(-((x - hot[0]) ** 2 + (y - hot[1]) ** 2 + (z - hot[2]) ** 2) / 2.0)
    fit, analysis = _fit(False, stress, (hot, 200.0))
    D = np.zeros(fit.grid.shape, np.float32)
    step, about = fit.step(D, analysis, sf=0.5)
    assert 0.4 < _at(fit, step, hot) <= SH.GROW_MOST * fit.h + 1e-6
    assert _at(fit, step, (35.0, 5.0, 8.0)) == 0.0 and _at(fit, step, (5.0, 5.0, 8.0)) == 0.0
    assert float(step.min()) >= 0.0                                   # nothing in without lighten
    assert about["over"] > 0 and about["out"] == pytest.approx(SH.GROW_MOST * fit.h)
    # safe as asked (the check decides): nothing grows, whatever the surface's samples read
    still, about = fit.step(D, analysis, sf=2.0)
    assert float(np.abs(still).max()) == 0.0 and about["over"] == 0.0
    # the moved part is the part plus the move: thicker at the peak, the same far from it
    D = fit.advance(D, step)
    assert D.dtype == np.float32 and np.array_equal(D, D.astype(np.float16).astype(np.float32))
    assert float(np.abs(D[:SH.EDGE]).max()) == 0.0 and float(np.abs(D[:, :, -SH.EDGE:]).max()) == 0.0
    moved = fit.body(D)
    above = (hot[0], hot[1], hot[2] + 0.3)
    assert F.sample(fit.base, above) > 0 > F.sample(moved, above)
    far = (35.0, 5.0, 8.3)
    assert F.sample(moved, far) == pytest.approx(F.sample(fit.base, far), abs=1e-5)
    assert fit.body(np.zeros_like(D)) is fit.base


def test_quiet_members_move_in_only_with_lighten_and_never_by_supports():
    quiet = lambda x, y, z: 20.0 + 0.0 * (x + y + z)
    fit, analysis = _fit(True, quiet)
    D = np.zeros(fit.grid.shape, np.float32)
    step, about = fit.step(D, analysis, sf=5.0)
    middle = _at(fit, step, (20.0, 5.0, 8.0))
    assert -SH.SHRINK_MOST * fit.h - 1e-6 <= middle < -0.5 * SH.SHRINK_MOST * fit.h
    # by the support's faces (within the skin's reach and an element) it moves in far less
    assert abs(_at(fit, step, (0.5, 5.0, 8.0))) < 0.5 * abs(middle)
    # not while the part is no more than SLACK safer than asked, and not without lighten
    step, _ = fit.step(D, analysis, sf=2.0 * (1 + SH.SLACK))
    assert float(np.abs(step).max()) == 0.0
    fit, analysis = _fit(False, quiet)
    step, _ = fit.step(D, analysis, sf=5.0)
    assert float(np.abs(step).max()) == 0.0


def test_a_member_at_its_thinnest_does_not_move_in():
    quiet = lambda x, y, z: 20.0 + 0.0 * (x + y + z)
    space, pre, rebuild, body, conditions, analysis = _bar(quiet)
    fit = SH.Fit(body, pre, rebuild, space, None, None, conditions, h=1.0, allowed=100.0, target=2.0, lighten=True,
                 thinnest=6.0, reach=1.0)   # (the bar is 6 mm thick)
    step, _ = fit.step(np.zeros(fit.grid.shape, np.float32), analysis, sf=5.0)
    assert abs(_at(fit, step, (20.0, 5.0, 8.0))) < 0.01


def test_rounds_keep_the_lightest_that_reaches_the_target_and_go_on_from_a_saved_state():
    hot = (20.0, 5.0, 8.0)
    # (over the limit all the way up to the design space's top face: the surface keeps moving)
    stress = lambda x, y, z: 50.0 + 150.0 * np.exp(-((x - hot[0]) ** 2 + (y - hot[1]) ** 2) / 2.0) + 0.0 * z
    fit, analysis = _fit(False, stress, (hot, 200.0))
    # a made-up analysis: the safety factor rises by 0.5 a round, the mass by 1 g
    made = {}

    def check(body, k):
        made[k] = body
        return SimpleNamespace(fields=analysis.fields, report={**analysis.report, "min_safety": 0.5 + 0.5 * k,
                                                               "mass": 10.0 + k, "max_displacement": 1.0})
    first = check(fit.base, 0)
    saves = []
    state, body, res = SH.run(fit, first, check, 2, save=saves.append)
    assert len(state["history"]) == 3 and int(state["best"]) == 2 and not SH.finished(state, 3)
    assert SH.finished(state, 2) and body is made[2] and res.report["min_safety"] == 1.5
    assert len(saves) == 2 + 1   # (after every round, and at the end)
    # raised to 4: round 3 runs from the saved next move and reaches the 2 asked, so nothing moves on: settled
    state, body, res = SH.run(fit, first, check, 4, saved={k: np.asarray(v) for k, v in state.items()})
    assert [int(r[0]) for r in state["history"]] == [0, 1, 2, 3] and int(state["best"]) == 3
    assert res.report["min_safety"] == 2.0 and bool(state["settled"]) and SH.finished(state, 50)
    # nothing over the limit any more: settled, whatever the rounds
    fit, analysis = _fit(False, lambda x, y, z: 50.0 + 0.0 * (x + y + z))
    first = SimpleNamespace(fields=analysis.fields, report={**analysis.report, "min_safety": 2.0, "mass": 10.0,
                                                            "max_displacement": 1.0})
    state, body, res = SH.run(fit, first, check, 5)
    assert len(state["history"]) == 1 and bool(state["settled"]) and SH.finished(state, 50) and body is fit.base
