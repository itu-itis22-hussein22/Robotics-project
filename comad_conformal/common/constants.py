"""Verified facts about CoMaD HR data and the InteRACT code base.

Everything here was checked in the pilots (v1-v3) or read from the CoMaD / InteRACT
repositories. Do not change these values unless the dataset release changes.

Units: the JSON data are in METRES. Internally everything stays in metres; results are
reported in cm (clearances, margins) or mm (FDE). Use M_TO_CM / M_TO_MM for conversion.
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

# Arm joints used for the clearance: L/R elbow and L/R wrist. They are markers 3..6 of the
# 11-marker list, which are also positions 3..6 of the 9-joint set (the first 7 entries of
# ALICE_JOINTS are the identity). Checked with bone lengths in v1:
# shoulder-elbow ~0.29 m, elbow-wrist ~0.27-0.30 m, wrist-hand ~0.07-0.10 m.
ARM_JOINTS: tuple[int, ...] = (3, 4, 5, 6)

# The HR "bob" stream (Person_2) has only 2 points. Its physical meaning was NOT verified
# (possibly the teleoperator's hands). Only the alignment model consumes it.
BOB_JOINTS: tuple[int, ...] = (0, 1)

# --------------------------------------------------------------------------------------
# Robot stream: 12 points along the Franka Emika kinematic chain. Consecutive gaps of
# ~0.316, 0.082, 0.393, 0.088, 0.107 m match the Franka DH parameters (d1=0.333/0.316,
# a=0.0825, d5=0.384/0.393, a7=0.088, flange d=0.107). Points 8, 9 and 10 coincide; point
# 11 is the most distal point, ~0.14 m beyond them, and is used as the gripper g(t).
# This was inferred from geometry; no documentation states it.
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
# The current release has train and test only (no val); 'val' is kept so that a future
# release with a val split is picked up automatically. Order matters for fold assignment.
SPLITS: tuple[str, ...] = ("train", "val", "test")
# Episodes with an empty robot stream in the current release (dropped by episodes.py):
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
