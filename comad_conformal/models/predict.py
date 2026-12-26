"""Predictions in the three information settings, saved as compact .npz archives.

Settings (what the predictor knows about the robot's next second):
  P   planned / retrospective: the RECORDED robot future is the model input and g~ = g.
      Optimistic upper bound (the recording may already contain the teleoperator's reaction).
  O   online: constant-velocity extrapolation of both observed robot points (last two frames).
  O2  online: straight line at the current gripper speed toward the task reach target (k-means
      centre of training reach end points) that best matches the current heading.
InteRACT's forward_inference consumes only robot_future[:, -1:] (the final future position of
both robot points), so for O / O2 only the extrapolated END point reaches the model; the
full extrapolated gripper path is used as g~ for the predicted clearance.

Saved arrays per (model, seed, fold seed, rotation), over ALL windows of all episodes:
  ep, start, c, cnow                 (shared by all predictors)
  d_<S>  (N,T)  per-frame min_j ||g~_S(t) - ^y_j(t)||    -> ^c = d.min(1)
  e_<S>  (N,T)  per-frame max_j ||^y_j(t) - y_j(t)||      (zone score)
  fde_<S> (N,)  final-frame error, mm
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from common.constants import ARM_JOINTS, GRIPPER, T_IN, T_OUT, TASKS
from conformal.scores import arm_error, clearance, constant_velocity, current_distance, dist_over_joints, fde_mm

# --------------------------------------------------------------------------------------
# Setting O2: task reach targets (numpy / scikit-learn only)
# --------------------------------------------------------------------------------------


def reach_end_points(e: dict, speed_threshold: float = 0.10, min_run: int = 3, hz: int = 15) -> list[np.ndarray]:
    """Reach end points of one episode: gripper position right after each run of >= min_run frames
    with speed > speed_threshold (m/s) on valid frames (last frame of the run if the episode ends
    or that frame is invalid)."""
    g = e["r"][:, GRIPPER]
    valid = ~(np.all(e["r"] == 0, -1).any(1))
    s = np.r_[0, np.linalg.norm(np.diff(g, axis=0), axis=-1) * hz]  # speed in m/s at 15 Hz
    mov = (s > speed_threshold) & valid & np.r_[False, valid[:-1]]  # both frames of the difference valid
    pts, f = [], 0
    while f < len(g):
        if mov[f]:
            j = f
            while j < len(g) and mov[j]:
                j += 1
            if j - f >= min_run:
                k = min(j, len(g) - 1)
                pts.append(g[k] if valid[k] else g[j - 1])
            f = j
        else:
            f += 1
    return pts


def fit_reach_targets(eps: list[dict], train_idx: Iterable[int], task: str, k_range=(2, 6), n_init: int = 10,
                      seed: int = 0, speed_threshold: float = 0.10, min_run: int = 3) -> dict:
    """k-means on the training episodes' reach end points of one task; k chosen by silhouette."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    train_idx = set(train_idx)
    P = np.array([p for i, e in enumerate(eps) if e["task"] == task and i in train_idx
                  for p in reach_end_points(e, speed_threshold, min_run)])
    best = None
    for k in range(k_range[0], k_range[1] + 1):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(P)
        sc = silhouette_score(P, km.labels_)
        if best is None or sc > best[0]:
            best = (sc, k, km.cluster_centers_)
    return dict(n_points=int(len(P)), k=int(best[1]), silhouette=float(best[0]), centres=best[2])


def o2_gripper_path(g_now: np.ndarray, v: np.ndarray, centres: np.ndarray, T: int = T_OUT,
                    min_speed: float = 1e-3) -> np.ndarray:
    """g~(t) = g(t0) + min(t |v|, |c* - g(t0)|) * unit(c* - g(t0)), t = 1..T.

    c* = centre with the largest cosine(v, c - g(t0)); if |v| < min_speed (1 mm/frame) the nearest centre.
    g_now, v: (N,3) with v = g(t0) - g(t0-1); returns (N,T,3).
    """
    sp = np.linalg.norm(v, axis=-1)
    to = centres[None] - g_now[:, None]
    dist = np.linalg.norm(to, axis=-1)
    cos = (to * v[:, None]).sum(-1) / (dist * sp[:, None] + 1e-9)
    j = np.where(sp < min_speed, dist.argmin(1), cos.argmax(1))
    n = np.arange(len(j))
    u = to[n, j] / (dist[n, j][:, None] + 1e-9)
    steps = np.minimum(np.arange(1, T + 1)[None] * sp[:, None], dist[n, j][:, None])  # stop at the centre
    return g_now[:, None] + steps[:, :, None] * u[:, None]


def o2_paths_for_rotation(eps: list[dict], W: dict, train_idx: Iterable[int], cfg: dict,
                          tasks: Iterable[str] = TASKS) -> tuple[np.ndarray, dict]:
    """O2 gripper paths for all windows, clusters fit on this rotation's training episodes. Returns (GT, info)."""
    R = W["R"]
    Gl, Gp = R[:, T_IN - 1, GRIPPER], R[:, T_IN - 2, GRIPPER]
    V = Gl - Gp
    tkw = np.array([eps[i]["task"] for i in W["ep"]])
    GT = np.zeros((len(Gl), T_OUT, 3), np.float32)
    info = {}
    train_idx = list(train_idx)
    for t in tasks:
        cl = fit_reach_targets(eps, train_idx, t, tuple(cfg["k_range"]), cfg["kmeans_n_init"], cfg["kmeans_seed"],
                               cfg["speed_threshold"], cfg["min_run"])
        m = tkw == t
        GT[m] = o2_gripper_path(Gl[m], V[m], cl["centres"], T_OUT, cfg["min_speed_per_frame"])
        info[t] = dict(n_points=cl["n_points"], k=cl["k"], silhouette=cl["silhouette"], centres=np.round(cl["centres"], 3).tolist())
    return GT, info


# --------------------------------------------------------------------------------------
# Gripper paths and summary arrays (numpy)
# --------------------------------------------------------------------------------------


def gripper_paths(W: dict, o2_path: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """g~ per setting: P recorded, O constant velocity, O2 task goal (if given)."""
    R = W["R"]
    Gl, Gp = R[:, T_IN - 1, GRIPPER], R[:, T_IN - 2, GRIPPER]
    out = {"P": R[:, T_IN:, GRIPPER], "O": constant_velocity(Gl, Gp, T_OUT)}
    if o2_path is not None:
        out["O2"] = o2_path
    return out


def truth_arrays(W: dict) -> dict[str, np.ndarray]:
    """True clearance c (recorded g) and current distance c_now, shared by all predictors."""
    A, R = W["A"], W["R"]
    return dict(ep=W["ep"], start=W["start"], c=clearance(R[:, T_IN:, GRIPPER], A[:, T_IN:]),
                cnow=current_distance(R[:, T_IN - 1, GRIPPER], A[:, T_IN - 1]))


def summarise(W: dict, yhat: dict[str, np.ndarray], paths: dict[str, np.ndarray], arm=ARM_JOINTS) -> dict[str, np.ndarray]:
    """Arrays to save for one predictor: d_S, e_S, fde_S for every setting S in yhat."""
    Y = W["A"][:, T_IN:]
    out = truth_arrays(W)
    for S, Yh in yhat.items():
        out[f"d_{S}"] = dist_over_joints(paths[S], Yh, arm)
        out[f"e_{S}"] = arm_error(Yh, Y, arm)
        out[f"fde_{S}"] = fde_mm(Yh, Y)
    return out


def constant_velocity_human(W: dict) -> np.ndarray:
    """Non-learned predictor: each human joint extrapolated at its last velocity (N,T,9,3)."""
    A = W["A"]
    return constant_velocity(A[:, T_IN - 1], A[:, T_IN - 2], T_OUT)


# --------------------------------------------------------------------------------------
# Model inputs and inference (torch, imported lazily)
# --------------------------------------------------------------------------------------


def model_inputs(a, r, b, setting: str, zero_robot_future: bool = False, o2_shift=None):
    """Torch inputs exactly as hr_transfer.py / the pilots' run.py build them.

    a (B,30,9,3), r (B,30,2,3), b (B,30,2,3) or None. All streams are flattened to (B,30,3J).
    The offset is the human's last observed frame; robot and bob streams (6 values) are shifted by
    its LAST 6 values (the human's two hand markers), the repo's relative representation.
    Marginal: the robot future is zeroed AFTER building it, so the decoder query reduces to the
    encoder bias (like the HH marginal's bob_future.fill_(0)) and no robot information enters.
    """
    import torch

    B = a.shape[0]
    af = a.reshape(B, T_IN + T_OUT, -1)
    rf_ = r.reshape(B, T_IN + T_OUT, -1)
    off = af[:, T_IN - 1].unsqueeze(1)
    ah, afut = af[:, :T_IN] - off, af[:, T_IN:] - off
    rh = rf_[:, :T_IN] - off[:, :, -6:]
    if setting == "P":
        rfut = rf_[:, T_IN:] - off[:, :, -6:]
    elif setting == "O":  # constant velocity of both robot points; only rfut[:, -1] is consumed
        last, prev = rf_[:, T_IN - 1], rf_[:, T_IN - 2]
        steps = torch.arange(1, T_OUT + 1, dtype=a.dtype)[None, :, None]
        rfut = last[:, None] + steps * (last - prev)[:, None] - off[:, :, -6:]
    elif setting == "O2":  # both robot points translated rigidly by g~(15) - g(t0); repeated over t
        fin = r[:, T_IN - 1] + o2_shift[:, None]  # (B,2,3)
        rfut = fin.reshape(B, 1, 6).repeat(1, T_OUT, 1) - off[:, :, -6:]
    else:
        raise ValueError(setting)
    if zero_robot_future:
        rfut = torch.zeros_like(rfut)
    bh = bfut = None
    if b is not None:
        bf = b.reshape(B, T_IN + T_OUT, -1)
        bh, bfut = bf[:, :T_IN] - off[:, :, -6:], bf[:, T_IN:] - off[:, :, -6:]
    return ah, afut, rh, rfut, bh, bfut, off


def predict_human(model, W: dict, setting: str, device: str, batch: int = 1024, zero_robot_future: bool = False,
                  o2_shift: np.ndarray | None = None) -> np.ndarray:
    """^y for all windows in one setting via forward_inference (bob stream unused). Returns (N,T,9,3)."""
    import torch

    A, R = torch.tensor(W["A"]), torch.tensor(W["R"])
    S = torch.tensor(o2_shift) if o2_shift is not None else None
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(A), batch):
            sl = slice(i, i + batch)
            ah, _, rh, rfut, _, _, off = model_inputs(A[sl], R[sl], None, setting, zero_robot_future,
                                                      S[sl] if S is not None else None)
            p, _ = model.forward_inference(ah.to(device), None, None, rh.to(device), rfut.to(device))
            out.append((p.cpu() + off).reshape(-1, T_OUT, 9, 3))
    return torch.cat(out).numpy()


def predict_model(model, kind: str, W: dict, settings: Iterable[str], device: str, batch: int,
                  o2_path: np.ndarray | None) -> dict[str, np.ndarray]:
    """Predict all settings for a learned model and summarise to saved arrays."""
    zero = kind == "marginal"  # true marginal: no robot future
    shift = None
    if o2_path is not None:
        shift = (o2_path[:, -1] - W["R"][:, T_IN - 1, GRIPPER]).astype(np.float32)  # rigid shift of both points
    yhat = {S: predict_human(model, W, S, device, batch, zero, shift if S == "O2" else None) for S in settings}
    return summarise(W, yhat, gripper_paths(W, o2_path))


def predict_cv(W: dict, settings: Iterable[str], o2_path: np.ndarray | None) -> dict[str, np.ndarray]:
    """Constant-velocity human with the setting's gripper path (P / O / O2)."""
    Ycv = constant_velocity_human(W)
    return summarise(W, {S: Ycv for S in settings}, gripper_paths(W, o2_path))
