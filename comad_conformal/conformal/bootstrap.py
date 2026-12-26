"""Bootstrap confidence intervals over evaluation episodes and over participants.

The 5 rotations overlap and the 20 window draws are averaged, so they are not independent
replications. Intervals therefore resample the evaluation UNITS: episodes, or participants
(Person_1 IDs, assumed to identify the same person across tasks). Inputs are per-episode
values already averaged over the sub1 draws. Model-training noise is not included.
"""
from __future__ import annotations

import numpy as np


def episode_bootstrap(per_episode: dict[str, np.ndarray], n_boot: int, rng: np.random.Generator,
                      level: float = 95.0) -> dict[str, list[float]]:
    """{name: [point estimate, lo, hi]}. All statistics share the same resampled episode indices."""
    names = list(per_episode)
    n = len(per_episode[names[0]])
    B = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, n)
        B.append([per_episode[k][ii].mean() for k in names])
    B = np.array(B)
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    return {k: [float(per_episode[k].mean())] + np.percentile(B[:, j], [lo, hi]).tolist() for j, k in enumerate(names)}


def participant_bootstrap(per_episode: dict[str, np.ndarray], participant: np.ndarray, n_boot: int,
                          rng: np.random.Generator, level: float = 95.0) -> dict | None:
    """Resample participants with replacement; each drawn participant contributes all its episodes.

    Returns {'n_participants': P, name: [lo, hi], ...} or None if there is only one participant.
    In the pilot the same Generator was used right after the episode bootstrap, so call this
    after episode_bootstrap with the same rng to reproduce.
    """
    up = np.unique(participant)
    if len(up) <= 1:
        return None
    names = list(per_episode)
    where = {p: np.where(participant == p)[0] for p in up}
    B = []
    for _ in range(n_boot):
        ps = rng.choice(up, len(up))
        ii = np.concatenate([where[p] for p in ps])
        B.append([per_episode[k][ii].mean() for k in names])
    B = np.array(B)
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    out: dict = {"n_participants": int(len(up))}
    for j, k in enumerate(names):
        out[k] = np.percentile(B[:, j], [lo, hi]).tolist()
    return out
