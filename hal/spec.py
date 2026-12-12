"""Single source of truth for observations, actions and coordinate frames.

Both ``train/`` and ``runtime/`` import this module. Never duplicate dimensional
constants or coordinate transforms in a policy, stage agent or deployment
adapter: a mismatch here is a CI failure by design (anti train/deploy drift).

Frame convention
----------------
* world: station frame, right-handed, Z up, metres.
* robot local: origin at the fixed waist yaw axis projected onto the table,
  X forward, Y left, Z up; rotated by torso yaw around +Z.
* local observations are *relative* positions (target - end effector), never
  absolute world positions. Policies therefore stay station-relative.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping

import numpy as np

# ---------------------------------------------------------------------------
# Contract version
# ---------------------------------------------------------------------------
CONTRACT_VERSION = "egg-waffle-contract-v2.0.0-g1d19"
SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Robot / action dimensions
# ---------------------------------------------------------------------------
# Unitree G1-D 19-DoF contract. The order is frozen and must never be reordered:
# [lift_sync, torso_pitch(Yaw_Joint), torso_yaw(torso_Joint),
#  left_arm(7), right_arm(7), left_gripper, right_gripper]
NUM_ARM_JOINTS = 14
NUM_GRIPPERS = 2
NUM_JOINTS = 19
ACTION_DIM = NUM_JOINTS
LIFT_ACTION_INDEX = 0
TORSO_PITCH_ACTION_INDEX = 1
TORSO_YAW_ACTION_INDEX = 2
LEFT_ARM_SLICE = slice(3, 10)
RIGHT_ARM_SLICE = slice(10, 17)
GRIPPER_ACTION_INDICES = (17, 18)
LEFT_GRIPPER_INDEX = 17
RIGHT_GRIPPER_INDEX = 18
ACTION_NAMES = (
    "lift_sync",
    "torso_pitch",
    "torso_yaw",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
    "left_gripper",
    "right_gripper",
)
JOINT_NAMES = ACTION_NAMES
PHYSICAL_JOINT_NAMES = (
    "LZ_mt",
    "LZ_it",
    "Yaw_Joint",
    "torso_Joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "left_gripper_joint",
    "right_gripper_joint",
)

# Normalized policy action in [-1, 1]. The HAL maps the last two channels to
# gripper opening in [0, 1] (0 closed, 1 open).
ACTION_LOW = np.array([-1.0] * ACTION_DIM, dtype=np.float32)
ACTION_HIGH = np.array([1.0] * ACTION_DIM, dtype=np.float32)
ACTION_MID = (ACTION_HIGH + ACTION_LOW) / 2.0
ACTION_SCALE = (ACTION_HIGH - ACTION_LOW) / 2.0
GRIPPER_OPEN_RANGE = (0.0, 1.0)

# ---------------------------------------------------------------------------
# Observation dimensions (flattened, fixed layout)
# ---------------------------------------------------------------------------
OBS_LAYOUT: dict[str, tuple[int, int]] = {
    "joint_pos": (0, 19),
    "joint_vel": (19, 38),
    "ee_pose_left": (38, 45),       # xyz + quat (x, y, z, w)
    "ee_pose_right": (45, 52),
    "ee_force_left": (52, 55),      # local N
    "ee_force_right": (55, 58),
    "torso_yaw": (58, 59),          # rad, redundant with joint_pos[2]
    "target_rel_left": (59, 62),    # local frame, metres
    "target_rel_right": (62, 65),
    "stage_onehot": (65, 70),       # stages 1..5
    "gripper_state": (70, 72),      # normalized 0..1 opening
}
OBS_DIM = 72
NUM_STAGES = 5

# ---------------------------------------------------------------------------
# 16-step history: (q, dq, action, f_ee) -> (16, 63)
# ---------------------------------------------------------------------------
HISTORY_LEN = 16
HIST_LAYOUT: dict[str, tuple[int, int]] = {
    "q": (0, 19),
    "dq": (19, 38),
    "action": (38, 57),
    "f_ee": (57, 63),               # 3 left + 3 right, local N
}
HIST_DIM = 63
HISTORY_SHAPE = (HISTORY_LEN, HIST_DIM)
ACTOR_INPUT_DIM = OBS_DIM + HISTORY_LEN * HIST_DIM  # 1080; flattened actor MLP
CRITIC_PRIVILEGED_DIM = 20

# ---------------------------------------------------------------------------
# Safety constants (mirrored in configs/acceptance_criteria.yaml)
# ---------------------------------------------------------------------------
FREE_MOVE_CONTACT_N = 20.0
CONTROLLED_CONTACT_N = 45.0
HARD_LIMIT_N = 95.0
CONTACT_CLEAR_N = 2.0
MAX_TILT_DEG = 5.0
RETREAT_Z_M = (0.03, 0.05)
Z_CLEARANCE_RANGE = (0.10, 0.25)
VLM_TIMEOUT_S = 5.0
ORDER_DEBOUNCE_S = 5.0
ORDER_DISPATCH_SLA_S = 3.0
PICKUP_RESET_WINDOW_S = 5.0
UNCLAIMED_REMINDER_S = 60.0
MAX_CONSECUTIVE_FAILURES = 2

STAGE_NAMES = {
    1: "intake",
    2: "fetch",
    3: "cook",
    4: "pack",
    5: "serve",
}
SKILL_IDS = (
    "S1-1:grasp_carry_cup",
    "S1-2:pour_and_return",
    "S1-3:bimanual_flip",
    "S1-4:demold_waffle",
    "S1-5:bimanual_box_pack",
)
SKILL_TO_STAGE = {
    "S1-1:grasp_carry_cup": 2,
    "S1-2:pour_and_return": 3,
    "S1-3:bimanual_flip": 3,
    "S1-4:demold_waffle": 3,
    "S1-5:bimanual_box_pack": 4,
}


def contract_fingerprint() -> str:
    """Stable fingerprint written into every exported policy's metadata."""
    payload = (
        f"{CONTRACT_VERSION}|obs={OBS_DIM}|hist={HISTORY_SHAPE}|"
        f"act={ACTION_DIM}|skills={','.join(SKILL_IDS)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Frame transforms
# ---------------------------------------------------------------------------
def _as_vec3(value: Iterable[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"expected a 3-vector, got shape {arr.shape}")
    return arr


def world_to_local(
    point_world: Iterable[float] | np.ndarray,
    origin_world: Iterable[float] | np.ndarray = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
) -> np.ndarray:
    """Transform a world point into the robot-local (yawed) frame."""
    point = _as_vec3(point_world)
    origin = _as_vec3(origin_world)
    c, s = math.cos(-yaw_rad), math.sin(-yaw_rad)
    rel = point - origin
    return np.array(
        [c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]],
        dtype=np.float64,
    )


def local_to_world(
    point_local: Iterable[float] | np.ndarray,
    origin_world: Iterable[float] | np.ndarray = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
) -> np.ndarray:
    """Inverse of :func:`world_to_local`."""
    point = _as_vec3(point_local)
    origin = _as_vec3(origin_world)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array(
        [c * point[0] - s * point[1], s * point[0] + c * point[1], point[2]],
        dtype=np.float64,
    ) + origin


def world_vector_to_local(vec_world: Iterable[float], yaw_rad: float) -> np.ndarray:
    """Rotate a free vector (force/velocity) into the robot-local frame."""
    vec = _as_vec3(vec_world)
    c, s = math.cos(-yaw_rad), math.sin(-yaw_rad)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2]])


def local_vector_to_world(vec_local: Iterable[float], yaw_rad: float) -> np.ndarray:
    vec = _as_vec3(vec_local)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2]])


def quat_from_rotation_matrix(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to an ``(x, y, z, w)`` quaternion."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError(f"expected 3x3 rotation, got {r.shape}")
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        )
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        quat = np.array(
            [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        )
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        quat = np.array(
            [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        )
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        quat = np.array(
            [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
        )
    return quat / np.linalg.norm(quat)


def pose_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert a 4x4 (or 3x4) homogeneous transform to ``[x,y,z,qx,qy,qz,qw]``."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape not in ((4, 4), (3, 4)):
        raise ValueError(f"expected 4x4 or 3x4 transform, got {mat.shape}")
    return np.concatenate([mat[:3, 3], quat_from_rotation_matrix(mat[:3, :3])])


def relative_target_local(
    target_world: Iterable[float],
    ee_world: Iterable[float],
    base_world: Iterable[float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
) -> np.ndarray:
    """Target minus end-effector, expressed in the robot-local frame."""
    target = world_to_local(target_world, base_world, yaw_rad)
    ee = world_to_local(ee_world, base_world, yaw_rad)
    return target - ee


def compliance_direction(force_vec: Iterable[float]) -> np.ndarray:
    """Compliant retreat direction: +f_vec/|f_vec| plus a small +Z bias.

    The force is the reaction force measured at the end effector, so moving
    along +f_vec unloads the contact. The small +Z component lifts the tool
    away from the iron/table instead of sliding along it.
    """
    f = _as_vec3(force_vec)
    norm = float(np.linalg.norm(f))
    if norm < 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    direction = f / norm
    direction = direction + np.array([0.0, 0.0, 0.15], dtype=np.float64)
    return direction / np.linalg.norm(direction)


# ---------------------------------------------------------------------------
# Observation / action helpers
# ---------------------------------------------------------------------------
def zero_observation() -> np.ndarray:
    return np.zeros(OBS_DIM, dtype=np.float32)


def make_observation(
    *,
    joint_pos: Iterable[float] | None = None,
    joint_vel: Iterable[float] | None = None,
    ee_pose_left: Iterable[float] | None = None,
    ee_pose_right: Iterable[float] | None = None,
    ee_force_left: Iterable[float] | None = None,
    ee_force_right: Iterable[float] | None = None,
    torso_yaw: float = 0.0,
    target_rel_left: Iterable[float] = (0.0, 0.0, 0.0),
    target_rel_right: Iterable[float] = (0.0, 0.0, 0.0),
    stage: int = 1,
    gripper_state: Iterable[float] = (1.0, 1.0),
) -> np.ndarray:
    """Build an observation with the exact :data:`OBS_DIM` layout."""
    obs = zero_observation()
    joint_pos = np.zeros(NUM_JOINTS) if joint_pos is None else joint_pos
    joint_vel = np.zeros(NUM_JOINTS) if joint_vel is None else joint_vel
    ee_pose_left = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) if ee_pose_left is None else ee_pose_left
    ee_pose_right = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) if ee_pose_right is None else ee_pose_right

    def put(name: str, values: Iterable[float]) -> None:
        start, end = OBS_LAYOUT[name]
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.size != end - start:
            raise ValueError(f"{name}: expected {end - start} values, got {arr.size}")
        obs[start:end] = arr

    put("joint_pos", joint_pos)
    put("joint_vel", joint_vel)
    put("ee_pose_left", ee_pose_left)
    put("ee_pose_right", ee_pose_right)
    put("ee_force_left", np.zeros(3) if ee_force_left is None else ee_force_left)
    put("ee_force_right", np.zeros(3) if ee_force_right is None else ee_force_right)
    put("torso_yaw", [torso_yaw])
    put("target_rel_left", target_rel_left)
    put("target_rel_right", target_rel_right)
    if not 1 <= int(stage) <= NUM_STAGES:
        raise ValueError(f"stage must be in 1..{NUM_STAGES}, got {stage}")
    onehot = np.zeros(NUM_STAGES, dtype=np.float32)
    onehot[int(stage) - 1] = 1.0
    put("stage_onehot", onehot)
    put("gripper_state", gripper_state)
    return obs


def validate_observation(obs: Iterable[float]) -> np.ndarray:
    arr = np.asarray(obs, dtype=np.float32)
    if arr.shape != (OBS_DIM,):
        raise ValueError(f"observation must be ({OBS_DIM},), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("observation contains NaN/Inf")
    return arr


def clip_action(action: Iterable[float]) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float32)
    if arr.shape != (ACTION_DIM,):
        raise ValueError(f"action must be ({ACTION_DIM},), got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, ACTION_LOW, ACTION_HIGH)


def denormalize_grippers(action: Iterable[float]) -> np.ndarray:
    """Map normalized gripper channels to [0, 1] opening, leaving arms intact."""
    arr = clip_action(action).copy()
    for idx in GRIPPER_ACTION_INDICES:
        arr[idx] = (arr[idx] + 1.0) / 2.0
    return arr


def zero_history() -> np.ndarray:
    return np.zeros(HISTORY_SHAPE, dtype=np.float32)


def make_history_step(
    q: Iterable[float],
    dq: Iterable[float],
    action: Iterable[float],
    f_ee: Iterable[float],
) -> np.ndarray:
    row = np.zeros(HIST_DIM, dtype=np.float32)
    for name, values in (("q", q), ("dq", dq), ("action", action), ("f_ee", f_ee)):
        start, end = HIST_LAYOUT[name]
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.size != end - start:
            raise ValueError(f"history {name}: expected {end - start}, got {arr.size}")
        row[start:end] = arr
    return row


def append_history(history: np.ndarray, step: Iterable[float]) -> np.ndarray:
    """Append one step and keep the newest :data:`HISTORY_LEN` rows."""
    hist = np.asarray(history, dtype=np.float32)
    if hist.shape != HISTORY_SHAPE:
        raise ValueError(f"history must be {HISTORY_SHAPE}, got {hist.shape}")
    row = np.asarray(step, dtype=np.float32).reshape(-1)
    if row.size != HIST_DIM:
        raise ValueError(f"history step must have {HIST_DIM} values")
    return np.concatenate([hist[1:], row[None, :]], axis=0)


def validate_history(history: np.ndarray) -> np.ndarray:
    hist = np.asarray(history, dtype=np.float32)
    if hist.shape != HISTORY_SHAPE:
        raise ValueError(f"history must be {HISTORY_SHAPE}, got {hist.shape}")
    if not np.isfinite(hist).all():
        raise ValueError("history contains NaN/Inf")
    return hist


def validate_actor_inputs(obs: np.ndarray, history: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return validate_observation(obs), validate_history(history)


def contract_dict() -> Mapping[str, object]:
    """JSON-serializable contract summary for ONNX metadata / release bundle."""
    return {
        "contract_version": CONTRACT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "fingerprint": contract_fingerprint(),
        "obs_dim": OBS_DIM,
        "obs_layout": {k: list(v) for k, v in OBS_LAYOUT.items()},
        "history_len": HISTORY_LEN,
        "hist_dim": HIST_DIM,
        "history_shape": list(HISTORY_SHAPE),
        "hist_layout": {k: list(v) for k, v in HIST_LAYOUT.items()},
        "action_dim": ACTION_DIM,
        "action_names": list(ACTION_NAMES),
        "physical_joint_names": list(PHYSICAL_JOINT_NAMES),
        "action_low": ACTION_LOW.tolist(),
        "action_high": ACTION_HIGH.tolist(),
        "skill_ids": list(SKILL_IDS),
        "safety": {
            "free_move_contact_n": FREE_MOVE_CONTACT_N,
            "controlled_contact_n": CONTROLLED_CONTACT_N,
            "hard_limit_n": HARD_LIMIT_N,
            "clear_below_n": CONTACT_CLEAR_N,
            "max_tilt_deg": MAX_TILT_DEG,
        },
    }


def assert_contract() -> None:
    """Fail fast if a developer edits one layout entry but not another."""
    assert sum(end - start for start, end in OBS_LAYOUT.values()) == OBS_DIM
    assert sum(end - start for start, end in HIST_LAYOUT.values()) == HIST_DIM
    assert ACTION_LOW.shape == ACTION_HIGH.shape == (ACTION_DIM,)
    assert HISTORY_LEN == 16
    assert np.all(ACTION_LOW < ACTION_HIGH)
    # Layout ranges must be disjoint and contiguous.
    for layout in (OBS_LAYOUT, HIST_LAYOUT):
        cursor = 0
        for start, end in layout.values():
            assert start == cursor and end > start
            cursor = end


assert_contract()
