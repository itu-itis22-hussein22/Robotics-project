"""Train the human-robot stage of InteRACT, Marginal or Align for one rotation and seed.

Same recipe as the InteRACT repo's scripts/hr_transfer.py: start from the released HH checkpoint
and train on the rotation's two training folds for 30 epochs (Adam, batch 256, MPJPE loss), with
the recorded robot future (setting P) as input.

  interact  runs through forward_inference(). With 9 bob joints (needed to load the HH weights),
            forward() would fail on the 2-point bob stream; without alignment both give the
            same output.
  marginal  the repo's Marginal config and HH checkpoint. Its decoder still reads the robot goal,
            so we zero the robot future in training and prediction. Robot history is not
            encoded either, so no robot information enters.
  align     the repo's InteRACT-Align config with sliced bob encoder weights, so forward() runs
            as is. Loss = MPJPE + align_weight * alignment loss.
"""
from __future__ import annotations

import os
import time

import numpy as np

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
