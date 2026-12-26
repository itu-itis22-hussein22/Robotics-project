"""Clearance with K hypotheses.

Core method: ^c = min_k ^c_k (closest hypothesis), calibrated exactly like a single prediction.
No hypothesis probabilities are needed. The scoring head is used only for the ablation
^c_beta: min over the smallest set of hypotheses whose predicted probabilities sum to >= beta.
"""
from __future__ import annotations

import numpy as np

from common.constants import ARM_JOINTS


def clearance_per_hypothesis(g: np.ndarray, H: np.ndarray, arm=ARM_JOINTS) -> np.ndarray:
    """^c_k for every hypothesis. g (N,T,3) gripper path, H (N,K,T,9,3) hypotheses -> (N,K)."""
    dk = np.linalg.norm(g[:, None, :, None] - H[:, :, :, list(arm)], axis=-1).min(3)  # (N,K,T): min over arm joints
    return dk.min(2)


def min_over_k(chatk: np.ndarray) -> np.ndarray:
    """^c = min_k ^c_k (N,)."""
    return chatk.min(1)


def top_scored(chatk: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """^c of the hypothesis with the highest predicted probability."""
    return chatk[np.arange(len(chatk)), prob.argmax(1)]


def c_beta(chatk: np.ndarray, prob: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """^c_beta and the set size per window.

    Hypotheses are sorted by decreasing probability; the set is the smallest prefix whose
    cumulative probability is >= beta. beta -> 0 gives the top-scored hypothesis, beta = 1 all K.
    """
    o = np.argsort(-prob, 1)
    cs = np.cumsum(np.take_along_axis(prob, o, 1), 1)
    nk = (cs < beta).sum(1) + 1  # number of hypotheses needed to reach beta
    nk = np.minimum(nk, chatk.shape[1])  # guard against rounding (cumsum slightly < 1 at beta = 1)
    ck = np.take_along_axis(chatk, o, 1)
    mask = np.arange(chatk.shape[1])[None] < nk[:, None]
    return np.where(mask, ck, np.inf).min(1), nk


def fde_per_hypothesis_mm(H: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(N,K) final-frame error, mean over the 9 joints, mm. minFDE@K = fdek.min(1)."""
    return np.linalg.norm(H[:, :, -1] - Y[:, None, -1], axis=-1).mean(2) * 1000


def k5_variants(chatk: np.ndarray, prob: np.ndarray, betas=(0.5, 0.8)) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """All clearance variants evaluated in the pilot: min_k, top-scored, c_beta for each beta (+ set sizes)."""
    ch = {"min_k": min_over_k(chatk), "top_scored": top_scored(chatk, prob)}
    sizes = {}
    for b in betas:
        ch[f"c_beta={b}"], sizes[f"c_beta={b}"] = c_beta(chatk, prob, b)
    return ch, sizes
