"""Retrain the human-robot (HR) stage of InteRACT / Marginal / Align for one rotation and seed.

Recipe (pilots v2/v3, replicating scripts/hr_transfer.py): start from the released HH checkpoint,
train on the rotation's 2 training folds only, 30 epochs, Adam, batch 256, mpjpe_loss, always with
the RECORDED robot future (setting P) as input.

Model-specific handling (why):
  interact  align_rep = False. Trained through forward_inference(): with the 9-joint bob override
            (needed to load the HH weights) forward() would crash on the 2-point HR bob stream, and
            forward_inference() is identical to forward() when align_rep = False because the bob
            encodings never reach the output.
  marginal  repo config `Marginal` + HH Marginal checkpoint. The repo's HR Marginal still feeds the
            robot future as the decoder query, so we ZERO robot_future in training and prediction
            (query = encoder bias). With one_hist = True robot history is not encoded either, so no
            robot information enters: a true marginal. Trained through forward_inference().
  align     repo config `InteRACT-Align` (align_rep = True, 2-joint bob). HH bob encoder weights are
            sliced to the hand columns (models/setup_interact.py) so forward() runs unmodified. Loss =
            MPJPE + align_weight * align_loss (cosine alignment of history / future encodings).
            Predictions use forward_inference(), whose output equals forward()'s.
"""
from __future__ import annotations

import os
import time

import numpy as np

from common.constants import T_IN, T_OUT  # noqa: F401  (documented window sizes)
from data.episodes import stack_windows
from models.predict import model_inputs
from models.setup_interact import add_to_path, build_model, load_hh_weights


def train_hr_model(kind: str, eps: list[dict], train_idx: list[int], root: str, seed: int, epochs: int = 30,
                   lr: float = 1e-4, adam_default_lr: float = 1e-5, batch: int = 256, device: str = "cuda",
                   log_every: int = 1, pretrained: bool = True, on_epoch=None):
    """Train one HR model on the windows of episodes `train_idx`. Returns (model, log dict).

    pretrained = False keeps the random initialisation instead of the released HH weights (ablation).
    on_epoch(epoch, model) is called after every epoch, e.g. to save snapshots; it must not use the
    torch RNG, so that a snapshot at epoch n equals a run of n epochs.
    """
    import torch

    add_to_path(root)
    from interact.utils.loss_funcs import mpjpe_loss

    # Seed BEFORE building the model: instantiation draws the random init of the HR-only layers.
    torch.manual_seed(seed)
    np.random.seed(seed)
    W = stack_windows(eps, train_idx)
    A, R, Bb = torch.tensor(W["A"]), torch.tensor(W["R"]), torch.tensor(W["B"])
    N = len(A)
    print(kind, "train episodes", len(train_idx), "windows", N, "device", device, "seed", seed, flush=True)

    model, cfg = build_model(root, kind, device)
    if pretrained:
        load_hh_weights(model, root, kind, device)
    align_w = float(cfg.Training.align_weight) if kind == "align" else 0.0
    # Same call as hr_transfer.py: the 2nd positional argument (default lr) is overridden by the group lr.
    opt = torch.optim.Adam([{"params": model.parameters(), "lr": lr}], adam_default_lr)

    zero = kind == "marginal"
    log = {"epoch_mpjpe_mm": [], "epoch_align": [], "n_windows": int(N), "seed": int(seed)}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        tot = tal = 0.0
        for i in range(0, N, batch):
            b = perm[i:i + batch]
            ah, afut, rh, rfut, bh, bfut, _ = [x.to(device) for x in
                                               model_inputs(A[b], R[b], Bb[b], "P", zero_robot_future=zero)]
            if kind == "align":
                pred, al = model(ah, bh, bfut, rh, rfut)
                loss = mpjpe_loss(pred, afut)
                tot += loss.item() * len(b)
                tal += float(al) * len(b)
                loss = loss + align_w * al
            else:
                pred, _ = model.forward_inference(ah, None, None, rh, rfut)
                loss = mpjpe_loss(pred, afut)
                tot += loss.item() * len(b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        log["epoch_mpjpe_mm"].append(tot / N * 1000)
        log["epoch_align"].append(tal / N)
        if (ep + 1) % log_every == 0:
            print(f"epoch {ep + 1} train mpjpe {tot / N * 1000:.1f} mm align {tal / N:.3f} t={time.time() - t0:.0f}s", flush=True)
        if on_epoch is not None:
            on_epoch(ep + 1, model)
    log["train_seconds"] = time.time() - t0
    return model, log


def save_model(model, path: str) -> None:
    import torch

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def load_trained(kind: str, path: str, root: str, device: str):
    """Rebuild a model of `kind` and load a saved state_dict (HH weights are inside it)."""
    import torch

    model, _ = build_model(root, kind, device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
