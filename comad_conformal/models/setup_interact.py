"""Set up the InteRACT code base and build the three HR models with the pilots' fixes.

Run once on Colab:  python -m models.setup_interact --root /content/interact

What this does / why (every item was needed in the pilots):
  1. clone portal-cornell/interact, branch `release`, check out commit 8cd1c27 (the version
     all pilot numbers come from);
  2. `pip install -e .` plus torch-dct (used by the model code and by multihyp/wta.py);
  3. set `base_dev_dir` in the repo's config YAMLs (v1 fix (i); only the repo's own scripts
     read it, our training loop does not);
  4. the editable install did not register in v1 (v1 fix (iv)), so callers put the repo root on
     sys.path (see `add_to_path`).
The model-level fixes are implemented in `build_model` / `load_hh_weights` below (not as edits
of the repo's source files), so the cloned repo stays pristine.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.constants import (HH_CHECKPOINT_INTERACT, HH_CHECKPOINT_MARGINAL, INTERACT_BRANCH,  # noqa: E402
                              INTERACT_COMMIT, INTERACT_REPO_URL)

# Repo HR config names for our three models.
REPO_CONFIG = {"interact": "InteRACT", "marginal": "Marginal", "align": "InteRACT-Align"}

# Hydra overrides. The released HH checkpoints have 9-joint "bob" encoders (27 inputs), while
# training.yaml declares bob_joints_num = 2 for the HR models. For InteRACT and Marginal we
# therefore declare 9 bob joints so the HH weights load. The HR bob stream has only 2 points,
# so forward() would fail; these models are trained through forward_inference(), which never
# uses the bob stream (identical to forward() when align_rep = False). The alignment model keeps
# the repo's 2-joint bob config and instead gets its bob encoder weights sliced (see below).
HYDRA_OVERRIDES = {
    "interact": ["hr_models.InteRACT.bob_joints_list=[0,1,2,3,4,5,6,7,8]", "hr_models.InteRACT.bob_joints_num=9"],
    "marginal": ["hr_models.Marginal.bob_joints_list=[0,1,2,3,4,5,6,7,8]", "hr_models.Marginal.bob_joints_num=9"],
    "align": [],
}

HH_CHECKPOINT = {"interact": HH_CHECKPOINT_INTERACT, "marginal": HH_CHECKPOINT_MARGINAL, "align": HH_CHECKPOINT_INTERACT}

# Align: the HH InteRACT checkpoint's bob encoders take 27 inputs (9 joints x 3). We keep columns
# 21:27 = HH bob joints 7 and 8 (L/R hand), the joints listed in the repo's HH configs
# (bob_joints_list: [7, 8]). This pairs the 2-point HR bob stream with the human's two hands,
# which is equivalent to a 9-joint bob whose other joints sit at the offset origin.
ALIGN_SLICED_KEYS = ("bob_global_hist_encoder.weight", "bob_global_future_encoder.weight")
ALIGN_SLICE = slice(21, 27)


def run(cmd: list[str], cwd: str | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def clone(root: str) -> None:
    """Clone the repo at the pinned commit (no-op if it already exists)."""
    if not os.path.isdir(os.path.join(root, ".git")):
        run(["git", "clone", "-b", INTERACT_BRANCH, INTERACT_REPO_URL, root])
    run(["git", "checkout", INTERACT_COMMIT], cwd=root)


def install(root: str) -> None:
    run([sys.executable, "-m", "pip", "install", "-q", "-e", root])
    run([sys.executable, "-m", "pip", "install", "-q", "torch-dct", "hydra-core", "omegaconf"])


def set_base_dev_dir(root: str) -> int:
    """Point every `base_dev_dir:` entry of the repo config YAMLs to `root`. Returns #files changed."""
    n = 0
    for fn in glob.glob(os.path.join(root, "config", "**", "*.yaml"), recursive=True):
        with open(fn) as f:
            s = f.read()
        s2 = re.sub(r"(?m)^(\s*base_dev_dir\s*:).*$", rf"\1 {root}", s)
        if s2 != s:
            with open(fn, "w") as f:
                f.write(s2)
            n += 1
    return n


def add_to_path(root: str) -> None:
    """Make `import interact` work even if the editable install did not register."""
    if root not in sys.path:
        sys.path.insert(0, root)


def check(root: str) -> None:
    """Fail early if the HH checkpoints are missing."""
    for p in set(HH_CHECKPOINT.values()):
        full = os.path.join(root, p)
        if not os.path.exists(full):
            raise FileNotFoundError(full)
    print("HH checkpoints found", flush=True)


# --------------------------------------------------------------------------------------
# Model construction (torch / hydra imported lazily so the rest of the code runs without them)
# --------------------------------------------------------------------------------------


def compose_config(root: str, kind: str):
    """Repo training config with our overrides for `kind`."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()  # allow repeated composition in one process
    with initialize_config_dir(config_dir=os.path.join(root, "config"), version_base=None):
        return compose(config_name="training", overrides=HYDRA_OVERRIDES[kind])


def build_model(root: str, kind: str, device: str):
    """Instantiate the HR model `kind` (interact | marginal | align). Returns (model, cfg).

    NOTE: instantiation consumes the torch RNG (random init of the robot encoders), so the caller
    must seed torch BEFORE calling this to reproduce the pilots.
    """
    import hydra

    add_to_path(root)
    cfg = compose_config(root, kind)
    model = hydra.utils.instantiate(cfg.hr_models[REPO_CONFIG[kind]], device=device).to(device)
    if kind == "interact":
        assert model.align_rep is False
    elif kind == "marginal":
        # repo Marginal: one_hist=True (robot history not encoded), conditional_forecaster=False
        assert model.hh.one_hist and not model.hh.conditional_forecaster and not model.align_rep
    else:
        assert model.align_rep is True and model.hh.conditional_forecaster and not model.hh.one_hist
    return model, cfg


def load_hh_weights(model, root: str, kind: str, device: str) -> None:
    """Initialise the HR model's human-human part from the released HH checkpoint."""
    import torch

    sd = torch.load(os.path.join(root, HH_CHECKPOINT[kind]), map_location=device)
    if kind == "align":
        for k in ALIGN_SLICED_KEYS:
            sd[k] = sd[k][:, ALIGN_SLICE].clone()  # 27 -> 6 input columns (HH bob hands)
    model.hh.load_state_dict(sd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/content/interact")
    ap.add_argument("--skip-install", action="store_true")
    a = ap.parse_args()
    clone(a.root)
    if not a.skip_install:
        install(a.root)
    print("base_dev_dir set in", set_base_dev_dir(a.root), "config files")
    check(a.root)


if __name__ == "__main__":
    main()
