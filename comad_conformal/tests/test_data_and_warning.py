"""Windows / missing-data rule, folds and rotations, scores, O2 path, onsets and lead time."""
import numpy as np

from common.constants import ARM_JOINTS
from conformal.scores import bound_zone, clearance, constant_velocity, score_zone, sigma_t
from data.episodes import fix_axes, window_starts
from data.folds import assign_folds, rotation_folds, rotation_masks
from models.predict import o2_gripper_path, reach_end_points
from warning.early_warning import detect_onsets, lead_times, recall_at_fa, window_lookup


def test_fix_axes():
    x = np.array([[[1.0, 2.0, 3.0]]])
    assert np.allclose(fix_axes(x), [[[-1.0, 3.0, 2.0]]])


def test_window_starts_missing_rule():
    T = 40
    a = np.ones((T, 9, 3)); b = np.ones((T, 2, 3)); r = np.ones((T, 2, 3))
    assert window_starts(a, b, r).tolist() == list(range(T - 30))  # last possible window excluded (repo)
    r[12, 1] = 0  # one robot point all-zero at frame 12 -> every window covering frame 12 is skipped
    s = window_starts(a, b, r)
    assert all(not (st <= 12 < st + 30) for st in s) and s.tolist() == []
    a2 = np.ones((80, 9, 3)); a2[5, 3] = 0
    s2 = window_starts(a2, np.ones((80, 2, 3)), np.ones((80, 2, 3)))
    assert s2.min() == 6 and len(s2) == 80 - 30 - 6


def test_folds_stratified_and_rotations_cover_each_episode_once():
    tasks = np.array(["cabinet"] * 82 + ["cart"] * 69 + ["tabletop"] * 44)
    f = assign_folds(tasks, 12345)
    assert np.array_equal(f, assign_folds(tasks, 12345))  # seedable
    for t in ("cabinet", "cart", "tabletop"):
        counts = np.bincount(f[tasks == t], minlength=5)
        assert counts.max() - counts.min() <= 1
    n_eval = np.zeros(len(tasks), int)
    for r in range(5):
        tr, ca, ev = rotation_masks(f, r)
        assert not (tr & ca).any() and not (tr & ev).any() and not (ca & ev).any()
        n_eval += ev
    assert np.all(n_eval == 1)
    assert rotation_folds(3) == ([3, 4], [0, 1], [2])


def test_constant_velocity_and_zone_bound_triangle_inequality():
    rng = np.random.default_rng(0)
    last, prev = rng.normal(size=(5, 9, 3)), rng.normal(size=(5, 9, 3))
    Y = constant_velocity(last, prev, 15)
    assert Y.shape == (5, 15, 9, 3) and np.allclose(Y[:, 0], 2 * last - prev)
    # zone bound: if every arm joint error is within q*sigma_t, L_B <= true clearance
    N, T = 200, 15
    g = rng.normal(size=(N, T, 3)); Ytrue = rng.normal(size=(N, T, 9, 3))
    Yhat = Ytrue + rng.normal(0, 0.05, size=Ytrue.shape)
    e = np.linalg.norm(Yhat[:, :, list(ARM_JOINTS)] - Ytrue[:, :, list(ARM_JOINTS)], axis=-1).max(2)
    sig = sigma_t(e, np.ones(N, bool))
    q = score_zone(e, sig).max()
    d = np.linalg.norm(g[:, :, None] - Yhat[:, :, list(ARM_JOINTS)], axis=-1).min(2)
    assert np.all(bound_zone(d, q, sig) <= clearance(g, Ytrue) + 1e-12)


def test_o2_path_moves_toward_centre_and_stops():
    g_now = np.zeros((2, 3)); v = np.array([[0.01, 0, 0], [0.0, 0, 0]])
    centres = np.array([[0.05, 0, 0], [-1.0, 0, 0], [0, 0.03, 0]])
    p = o2_gripper_path(g_now, v, centres, 15, 1e-3)
    assert np.allclose(p[0, 0], [0.01, 0, 0]) and np.allclose(p[0, -1], [0.05, 0, 0])  # heading match, stops at centre
    assert np.allclose(p[1], 0)  # zero speed: nearest centre chosen but no motion


def test_reach_end_points():
    T = 30
    r = np.ones((T, 2, 3))
    r[:, 1, 0] = np.r_[np.zeros(10), np.arange(1, 6) * 0.02, np.full(15, 0.1)]  # 5 fast frames (0.3 m/s)
    pts = reach_end_points({"r": r}, 0.10, 3)
    assert len(pts) == 1 and np.isclose(pts[0][0], 0.1)


def _toy_episode(dist):
    """Episode where every arm joint sits at the origin and the gripper at distance dist[f] along x."""
    T = len(dist)
    a = np.ones((T, 9, 3)); a[:, list(ARM_JOINTS)] = 0.0; a[:, :, 2] += 1.0  # keep no joint all-zero
    r = np.ones((T, 2, 3)); r[:, 1] = np.c_[dist, np.zeros(T), np.ones(T)]
    return {"a": a, "r": r}


def test_onsets_and_lead_time():
    dist = np.r_[np.full(30, 0.5), np.full(10, 0.1)]  # onset at frame 30
    ons = detect_onsets([_toy_episode(dist)], 0.2)
    assert ons == [(0, 30)]
    start = np.arange(0, 20)  # windows whose current frame is start + 14 = 14..33
    lookup = window_lookup(np.zeros(20, int), start)
    warn = np.zeros(20, bool); warn[(np.arange(20) + 14 >= 22) & (np.arange(20) + 14 <= 29)] = True  # frames 22..29
    lt = lead_times(ons, lookup, warn, 15)
    assert np.allclose(lt, [8 / 15])
    warn[:] = True
    assert np.allclose(lead_times(ons, lookup, warn, 15), [1.0])  # capped at 15 frames


def test_recall_at_fa_threshold():
    rng = np.random.default_rng(0)
    n = 5000
    c = rng.uniform(0, 1, n); cnow = np.full(n, 0.5)
    value = c + rng.normal(0, 0.05, n)
    r = recall_at_fa(value, c, cnow, np.array(["cart"] * n), 0.2, 0.10)
    assert abs(r["fa"] - 0.10) < 0.01 and r["recall"] > 0.9
