"""Fixed facts about the CoMaD human-robot data and the InteRACT code.

Units: the data are in metres and stay in metres internally. Results are reported in cm
(clearances, margins) or mm (FDE).
"""
from __future__ import annotations

# --------------------------------------------------------------------------------------
# Human stream ("Person_1" key of data.json): 11 markers, in the order of the CoMaD
# repo's utils.get_relevant_joints list.
# --------------------------------------------------------------------------------------
HUMAN_MARKERS_11: tuple[str, ...] = (
    "BackTop",        # 0
    "LShoulderBack",  # 1
    "RShoulderBack",  # 2
    "LElbowOut",      # 3
    "RElbowOut",      # 4
    "LWristOut",      # 5
    "RWristOut",      # 6
    "WaistLBack",     # 7  (not used by InteRACT)
    "WaistRBack",     # 8  (not used by InteRACT)
    "LHandOut",       # 9
    "RHandOut",       # 10
)

# The 9-joint set InteRACT uses: the 11 markers without the two waist markers.
# Resulting 9-joint order: BackTop, LShoulder, RShoulder, LElbow, RElbow, LWrist, RWrist, LHand, RHand.
ALICE_JOINTS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 9, 10)
N_HUMAN_JOINTS: int = len(ALICE_JOINTS)  # 9

# Arm joints used for the clearance: L/R elbow and L/R wrist, positions 3..6 in both the
# 11-marker and the 9-joint order. Bone lengths in the data: shoulder-elbow ~0.29 m,
# elbow-wrist ~0.27-0.30 m, wrist-hand ~0.07-0.10 m.
ARM_JOINTS: tuple[int, ...] = (3, 4, 5, 6)

# The HR "bob" stream (Person_2) has 2 points of unknown meaning (possibly the teleoperator's
# hands). Only the alignment model uses it.
BOB_JOINTS: tuple[int, ...] = (0, 1)

# --------------------------------------------------------------------------------------
# Robot stream: 12 points along the Franka arm. The gaps between consecutive points match the
# Franka DH parameters. Points 8-10 coincide; point 11 is the most distal one, ~0.14 m further,
# and is used as the gripper g(t). This is inferred from the geometry, not documented.
# --------------------------------------------------------------------------------------
N_ROBOT_POINTS: int = 12
FRANKA_CONSECUTIVE_GAPS_M: tuple[float, ...] = (0.316, 0.082, 0.393, 0.088, 0.107)
GRIPPER_BEYOND_POINTS_8_10_M: float = 0.14
ROBOT_POINTS_USED: tuple[int, ...] = (10, 11)  # the repo's HR loader keeps these two points
GRIPPER: int = 1  # index INTO ROBOT_POINTS_USED -> robot point 11

# --------------------------------------------------------------------------------------
# Time base and windows (same as interact/utils/comad_hr.py).
# --------------------------------------------------------------------------------------
RAW_HZ: int = 120
HZ: int = 15
DOWNSAMPLE: int = RAW_HZ // HZ  # 8: keep every 8th raw frame
T_IN: int = 15   # 1 s of history
T_OUT: int = 15  # 1 s of future
WINDOW_STRIDE: int = 1

# --------------------------------------------------------------------------------------
# Tasks, splits, participants.
# --------------------------------------------------------------------------------------
TASKS: tuple[str, ...] = ("cabinet", "cart", "tabletop")
# The data have train and test splits; 'val' is read too if it exists. The order matters for
# the fold assignment.
SPLITS: tuple[str, ...] = ("train", "val", "test")
# Episodes with an empty robot stream (dropped by episodes.py):
KNOWN_EMPTY_ROBOT_EPISODES: tuple[str, ...] = ("train/cabinet/60", "train/tabletop/14")
# metadata.json {"Person_1": id} is a dataset-wide user ID (user 2 appears in cabinet and cart).
PARTICIPANTS_BY_TASK: dict[str, tuple[int, ...]] = {
    "cabinet": (1, 2, 3),
    "cart": (2, 4, 5),
    "tabletop": (7, 10, 11),
}
PARTICIPANT_KEY: str = "Person_1"

# --------------------------------------------------------------------------------------
# Units.
# --------------------------------------------------------------------------------------
M_TO_CM: float = 100.0
M_TO_MM: float = 1000.0

# --------------------------------------------------------------------------------------
# External resources.
# --------------------------------------------------------------------------------------
COMAD_ZIP_URL: str = "https://cornell.box.com/shared/static/6ss0mfojdof8q1z9ru7go58rwxqbnel5.zip"  # 37 GB
INTERACT_REPO_URL: str = "https://github.com/portal-cornell/interact"
INTERACT_BRANCH: str = "release"
INTERACT_COMMIT: str = "8cd1c27"
HH_CHECKPOINT_INTERACT: str = "interact/checkpoints/HH_checkpoints/InteRACT/30.model"
HH_CHECKPOINT_MARGINAL: str = "interact/checkpoints/HH_checkpoints/Marginal/30.model"

# Predictor / setting names used in file names and result keys.
LEARNED_MODELS: tuple[str, ...] = ("interact", "marginal", "align")
ALL_SINGLE_PREDICTORS: tuple[str, ...] = LEARNED_MODELS + ("cv",)
SETTINGS: tuple[str, ...] = ("P", "O", "O2")
