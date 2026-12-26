"""K = 5 hypothesis heads with winner-takes-all (WTA) training, plus a scoring head (pilot k5.py).

Starting point: the trained InteRACT rotation model. Construction:
  * K copies of hh.forecast_head; head 0 keeps the original weights, heads 1..K-1 get Gaussian
    noise 0.05 * (per-tensor std) so they can specialise;
  * stage 1 (WTA, 10 epochs, Adam 1e-4): relaxed WTA loss
        (1 - eps) * min_k MPJPE_k + eps / (K-1) * sum_{k != winner} MPJPE_k,   eps = 0.05
    on per-sample MPJPE. Trained: decoder, decoder_linear, linear_proj_to_forecast, the robot-goal
    query encoder and the K heads. Encoders are frozen (computed under no_grad);
  * stage 2 (scorer, 30 epochs, Adam 1e-3): MLP (d -> 128 -> K) on mean-pooled decoder features,
    cross-entropy on argmin_k MPJPE_k. Used ONLY for the c_beta / top-scored ablation.
encode()/decode() re-implement forward_inference split at the encoder output; with K = 1 and the
original head, decode(encode(...)) reproduces forward_inference exactly (checked in eval mode).
"""
from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np

from common.constants import ARM_JOINTS, T_IN, T_OUT
from data.episodes import stack_windows
from models.predict import gripper_paths, model_inputs
from multihyp.hypotheses import clearance_per_hypothesis, fde_per_hypothesis_mm


def relaxed_wta_loss(L, eps: float = 0.05):
    """L: (B,K) per-sample losses -> scalar relaxed WTA loss; also returns the winner index per sample."""
    K = L.shape[1]
    mn, am = L.min(1)
    loss = ((1 - eps) * mn + eps / (K - 1) * (L.sum(1) - mn)).mean()
    return loss, mn, am


class K5:
    """Holds the base model, the K heads and the scorer; implements encode / decode."""

    def __init__(self, model, K: int = 5, noise: float = 0.05, hidden: int = 128, device: str = "cuda") -> None:
        import torch
        import torch.nn as nn

        self.model, self.hh, self.K, self.device = model, model.hh, K, device
        self.heads = nn.ModuleList([copy.deepcopy(self.hh.forecast_head) for _ in range(K)]).to(device)
        with torch.no_grad():
            for k in range(1, K):
                for p in self.heads[k].parameters():
                    p.add_(noise * p.std() * torch.randn_like(p))
        d_in = self.hh.decoder_linear.out_features if hasattr(self.hh.decoder_linear, "out_features") else 128
        self.scorer = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, K)).to(device)

    def encode(self, ah, rh):
        """Identical to forward_inference up to the encoder output (the frozen part)."""
        import torch
        import torch_dct as dct

        hh, model = self.hh, self.model
        d = ah[:, 1:] - ah[:, :-1]
        lo, *_ = hh.encoder(hh.alice_local_hist_encoder(dct.dct(d)), 1, None)
        g = torch.cat([hh.alice_global_hist_encoder(ah), model.robot_global_hist_encoder(rh)], 1)
        go, *_ = hh.encoder_global(g, 2, src_mask=None, global_feature=True)
        a_spe = torch.norm(ah - ah[:, -1].unsqueeze(1), dim=-1)
        r_spe = torch.norm(rh - ah[:, -1, model.robot_joint_indices].unsqueeze(1), dim=-1)
        spe = torch.exp(-torch.cat([a_spe, r_spe], 1)).unsqueeze(2)
        return torch.cat([lo, go + spe], 1)

    def decode(self, enc, rfut):
        """Decoder with the robot-goal query; returns (decoder features (B,15,d), hypotheses (B,K,15,27))."""
        import torch
        import torch_dct as dct

        hh = self.hh
        q = self.model.robot_global_future_encoder(rfut[:, -1:])  # only the final robot position is used
        do, *_ = hh.decoder(q, None, enc, None)
        do = hh.decoder_linear(do)
        do = hh.linear_proj_to_forecast(do.permute(0, 2, 1)).permute(0, 2, 1)
        hyps = torch.stack([torch.cumsum(dct.idct(h(do)), 1) for h in self.heads], 1)  # DCT -> velocities -> positions
        return do, hyps

    def per_sample_mpjpe(self, hyps, fut):
        import torch

        B = fut.shape[0]
        return torch.norm(hyps.reshape(B, self.K, T_OUT, 9, 3) - fut.reshape(B, 1, T_OUT, 9, 3), dim=-1).mean((2, 3))

    def decoder_params(self) -> list:
        hh = self.hh
        return (list(hh.decoder.parameters()) + list(hh.decoder_linear.parameters())
                + list(hh.linear_proj_to_forecast.parameters()) + list(self.model.robot_global_future_encoder.parameters()))


def train_k5(build_base: Callable[[], object], eps: list[dict], train_idx: list[int], seed: int, mcfg: dict,
             batch: int = 256, device: str = "cuda") -> tuple[K5, dict]:
    """WTA stage then scoring stage on the rotation's training windows (setting P inputs).

    build_base() must rebuild the trained single InteRACT model; it is called AFTER seeding because
    model instantiation consumes the torch RNG (pilot order: seed -> build -> heads -> scorer).
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_base()
    k5 = K5(model, mcfg["K"], mcfg["head_noise"], mcfg["score_hidden"], device)
    for p in model.parameters():
        p.requires_grad_(False)
    dec = k5.decoder_params()
    for p in dec:
        p.requires_grad_(True)
    W = stack_windows(eps, train_idx)
    A, R = torch.tensor(W["A"]), torch.tensor(W["R"])
    N = len(A)
    log: dict = {"wta_min_mpjpe_mm": [], "winners": [], "score_acc": []}

    # Sanity check: head 0 before fine-tuning == single model. The pilot ran it in TRAIN mode
    # (dropout active, so it printed ~0.1 m and consumed RNG); we keep that call for RNG
    # reproducibility and add the meaningful eval-mode check (expected 0.0).
    with torch.no_grad():
        ah, afut, rh, rfut, _, _, _ = [x.to(device) if x is not None else None for x in model_inputs(A[:64], R[:64], None, "P")]
        model.train()
        _, h0 = k5.decode(k5.encode(ah, rh), rfut)
        ref, _ = model.forward_inference(ah, None, None, rh, rfut)
        log["sanity_train_mode_diff"] = float((h0[:, 0] - ref).abs().max())
        model.eval(); k5.heads.eval()
        _, h0 = k5.decode(k5.encode(ah, rh), rfut)
        ref, _ = model.forward_inference(ah, None, None, rh, rfut)
        log["sanity_max_abs_diff_head0"] = float((h0[:, 0] - ref).abs().max())

    model.train(); k5.heads.train()  # dropout active during WTA (as in the pilot)
    opt = torch.optim.Adam(dec + list(k5.heads.parameters()), lr=mcfg["wta_lr"])
    t0 = time.time()
    for ep in range(mcfg["wta_epochs"]):
        perm = torch.randperm(N)
        tot, win = 0.0, np.zeros(k5.K)
        for i in range(0, N, batch):
            b = perm[i:i + batch]
            ah, afut, rh, rfut, _, _, _ = [x.to(device) if x is not None else None for x in model_inputs(A[b], R[b], None, "P")]
            with torch.no_grad():
                enc = k5.encode(ah, rh)
            _, hyps = k5.decode(enc, rfut)
            loss, mn, am = relaxed_wta_loss(k5.per_sample_mpjpe(hyps, afut), mcfg["wta_epsilon"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += mn.sum().item()
            win += np.bincount(am.cpu().numpy(), minlength=k5.K)
        log["wta_min_mpjpe_mm"].append(tot / N * 1000)
        log["winners"].append(win.astype(int).tolist())
        print(f"WTA epoch {ep + 1} min-mpjpe {tot / N * 1000:.1f} mm winners {win.astype(int).tolist()} t={time.time() - t0:.0f}s", flush=True)

    model.eval(); k5.heads.eval()
    opt2 = torch.optim.Adam(k5.scorer.parameters(), lr=mcfg["score_lr"])
    ce = nn.CrossEntropyLoss()
    for ep in range(mcfg["score_epochs"]):
        perm = torch.randperm(N)
        acc = 0
        for i in range(0, N, batch):
            b = perm[i:i + batch]
            ah, afut, rh, rfut, _, _, _ = [x.to(device) if x is not None else None for x in model_inputs(A[b], R[b], None, "P")]
            with torch.no_grad():
                do, hyps = k5.decode(k5.encode(ah, rh), rfut)
                tgt = k5.per_sample_mpjpe(hyps, afut).argmin(1)  # best hypothesis = class label
            lg = k5.scorer(do.mean(1))
            loss = ce(lg, tgt)
            opt2.zero_grad(); loss.backward(); opt2.step()
            acc += (lg.argmax(1) == tgt).sum().item()
        log["score_acc"].append(acc / N)
    return k5, log


def predict_k5(k5: K5, W: dict, settings, batch: int = 1024, arm=ARM_JOINTS) -> dict[str, np.ndarray]:
    """chatk_S (N,K), prob_S (N,K), fdek_S (N,K) for every setting (P / O; O2 is not used for K5)."""
    import torch

    A, R = torch.tensor(W["A"]), torch.tensor(W["R"])
    Y = W["A"][:, T_IN:]
    paths = gripper_paths(W)
    res = {"ep": W["ep"], "start": W["start"]}
    with torch.no_grad():
        for S in settings:
            H, PR = [], []
            for i in range(0, len(A), batch):
                sl = slice(i, i + batch)
                ah, _, rh, rfut, _, _, off = model_inputs(A[sl], R[sl], None, S)
                do, hyps = k5.decode(k5.encode(ah.to(k5.device), rh.to(k5.device)), rfut.to(k5.device))
                H.append((hyps.cpu() + off.unsqueeze(1)).reshape(-1, k5.K, T_OUT, 9, 3).numpy())
                PR.append(torch.softmax(k5.scorer(do.mean(1)), -1).cpu().numpy())
            H, PR = np.concatenate(H), np.concatenate(PR)
            res[f"chatk_{S}"] = clearance_per_hypothesis(paths[S], H, arm).astype(np.float32)
            res[f"prob_{S}"] = PR.astype(np.float32)
            res[f"fdek_{S}"] = fde_per_hypothesis_mm(H, Y).astype(np.float32)
            del H
    return res
