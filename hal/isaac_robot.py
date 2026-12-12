"""Unitree G1-D Isaac Lab adapter (remote GPU only).

The adapter is fail-closed:
* no silent CPU/Mock fallback;
* assets, gravity, joint mapping and F/T bodies are validated at connect;
* reset settles 20 physics steps and asserts |f_ee| < 1.0 N;
* normalized policy actions are converted to bounded joint increments, never
  applied directly as absolute joint angles;
* no RTX camera is created when ``no_video=True``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from hal import spec
from hal.base_robot import BaseRobot, HALActionResult, RobotState, StepResult
from runtime.config import ConfigError, load_robot_config, resolve_asset_path


class IsaacNotConfiguredError(RuntimeError):
    pass


class IsaacLabRobot(BaseRobot):
    def __init__(
        self,
        env: Any = None,
        *,
        config_path: str | Path = "configs/robot_and_station.yaml",
        assets_root: str | Path | None = None,
        headless: bool = True,
        no_video: bool = True,
        device: str = "cuda:0",
        env_factory: Callable[..., Any] | None = None,
        robot_name: str | None = None,
    ) -> None:
        if assets_root is not None:
            os.environ["EGG_WAFFLE_ASSETS_ROOT"] = str(assets_root)
        self.config = load_robot_config(config_path, require_assets=False)
        self.env = env
        self.env_factory = env_factory
        self.headless = bool(headless)
        self.no_video = bool(no_video)
        self.device = device
        self.robot_name = robot_name or str(self.config["scene"].get("robot_name", "robot"))
        self._app_launcher: Any = None
        self._app: Any = None
        self._owns_app = False
        self._robot: Any = None
        self._contact_sensor: Any = None
        self._connected = False
        self._estop = False
        self._logical_source_ids: list[list[int]] = []
        self._physical_names: list[str] = []
        self._tcp_body_ids: dict[str, int] = {}
        self._ft_body_ids: dict[str, list[int]] = {}
        self._targets = {
            "left": np.asarray(self.config["station"]["cup_dispenser"]["pose_xyz_m"], dtype=np.float64),
            "right": np.asarray(self.config["station"]["waffle_iron"]["pose_xyz_m"], dtype=np.float64),
        }

    # ------------------------------------------------------------------
    def connect(self) -> None:
        try:
            import isaaclab  # noqa: F401
        except Exception as exc:
            raise IsaacNotConfiguredError("Isaac Lab is not installed in this environment") from exc
        if self.env is None:
            if self.env_factory is None:
                raise IsaacNotConfiguredError(
                    "IsaacLabRobot requires a prebuilt env or an env_factory. "
                    "Pass the registered G1-D task factory; refusing to build a fake scene."
                )
            try:
                from isaaclab.app import AppLauncher
            except Exception as exc:
                raise IsaacNotConfiguredError("isaaclab.app.AppLauncher is unavailable") from exc
            app_cfg = {
                "headless": self.headless,
                # Cameras only come up when video/QC is explicitly requested.
                "enable_cameras": not self.no_video,
            }
            self._app_launcher = AppLauncher(app_cfg)
            self._app = self._app_launcher.app
            self._owns_app = True
            self.env = self.env_factory(
                app=self._app,
                config=self.config,
                assets_root=resolve_asset_path(self.config["robot"]["urdf_path"], self.config).parent,
                headless=self.headless,
                no_video=self.no_video,
            )
        if self.env is None:
            raise IsaacNotConfiguredError("env_factory returned None")
        self._validate_assets()
        self._robot = self.env.scene[self.robot_name]
        sensor_name = str(self.config["scene"].get("contact_sensor_name", "ee_contact"))
        self._contact_sensor = self.env.scene[sensor_name]
        self._check_gravity()
        self._resolve_joint_mapping()
        self._resolve_body_mapping()
        self._connected = True

    def _validate_assets(self) -> None:
        for key in ("robot.urdf_path", "scene.usd_path"):
            node: Any = self.config
            for part in key.split("."):
                node = node[part]
            resolved = resolve_asset_path(str(node), self.config)
            if not resolved.exists():
                raise IsaacNotConfiguredError(f"required G1-D asset not found ({key}): {resolved}")

    def _check_gravity(self) -> None:
        if bool(self.config["physics"].get("disable_gravity", True)):
            raise IsaacNotConfiguredError("physics.disable_gravity must be false for training/deployment")
        gravity = None
        for path in (("sim", "gravity"), ("sim", "cfg", "gravity"), ("scene", "physics_gravity")):
            node: Any = self.env
            found = True
            for attr in path:
                if not hasattr(node, attr):
                    found = False
                    break
                node = getattr(node, attr)
            if found and node is not None:
                gravity = node
                break
        if gravity is None:
            raise IsaacNotConfiguredError("could not read Isaac gravity; refusing blind training")
        gravity_arr = np.asarray(gravity, dtype=np.float64).reshape(-1)[:3]
        if gravity_arr.size != 3 or np.linalg.norm(gravity_arr) < 1e-6:
            raise IsaacNotConfiguredError(f"gravity is disabled/zero: {gravity_arr}")

    def _resolve_joint_mapping(self) -> None:
        joint_names = list(self._robot.data.joint_names)
        if len(joint_names) < 19:
            raise IsaacNotConfiguredError(f"G1-D articulation has only {len(joint_names)} joints")
        mapping = self.config["robot"]["joint_mapping"]
        # Keep left/right arms as two groups of seven.
        sources = [
            list(mapping["lift_sync"]["source_joints"]),
            [str(mapping["torso_pitch"])],
            [str(mapping["torso_yaw"])],
            [str(v) for v in mapping["left_arm"]],
            [str(v) for v in mapping["right_arm"]],
            [str(mapping["left_gripper"])],
            [str(mapping["right_gripper"])],
        ]
        flat = [name for group in sources for name in group]
        missing = [name for name in flat if name not in joint_names]
        if missing:
            raise IsaacNotConfiguredError(f"joint names not found in articulation: {missing}")
        self._logical_source_ids = [[joint_names.index(name) for name in group] for group in sources]
        self._physical_names = list(joint_names)

    def _resolve_body_mapping(self) -> None:
        body_names = list(self._robot.body_names)
        ee = self.config["robot"]["end_effector"]
        for key, body in (("left", ee["left_tcp_body"]), ("right", ee["right_tcp_body"])):
            if body not in body_names:
                raise IsaacNotConfiguredError(f"TCP body not found: {body}")
            self._tcp_body_ids[key] = body_names.index(body)
        sensor_bodies = list(getattr(self._contact_sensor, "body_names", body_names))
        for key, body in (("left", ee["left_ft_body"]), ("right", ee["right_ft_body"])):
            if body in sensor_bodies:
                self._ft_body_ids[key] = [sensor_bodies.index(body)]
            elif body in body_names:
                self._ft_body_ids[key] = [body_names.index(body)]
            else:
                raise IsaacNotConfiguredError(f"F/T body not found: {body}")

    def _require_connected(self) -> None:
        if not self._connected:
            raise IsaacNotConfiguredError("IsaacLabRobot.connect() must be called first")

    # ------------------------------------------------------------------
    def _np(self, value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def _logical_q(self) -> tuple[np.ndarray, np.ndarray]:
        q_all = self._np(self._robot.data.joint_pos[0]).reshape(-1)
        dq_all = self._np(self._robot.data.joint_vel[0]).reshape(-1)
        q = np.array([float(np.mean(q_all[ids])) for ids in self._logical_source_ids], dtype=np.float64)
        dq = np.array([float(np.mean(dq_all[ids])) for ids in self._logical_source_ids], dtype=np.float64)
        return q, dq

    def _body_pose(self, body_id: int) -> np.ndarray:
        pose = self._np(self._robot.data.body_pose_w[0, body_id])
        return spec.pose_from_matrix(pose)

    def get_state(self) -> RobotState:
        self._require_connected()
        q, dq = self._logical_q()
        limits = np.asarray(self.config["robot"]["joint_position_limits"], dtype=np.float64)
        denom = np.maximum(limits[:, 1] - limits[:, 0], 1e-8)
        gripper_open = (q[list(spec.GRIPPER_ACTION_INDICES)] - limits[list(spec.GRIPPER_ACTION_INDICES), 0]) / denom[
            list(spec.GRIPPER_ACTION_INDICES)
        ]
        return RobotState(
            q=q,
            dq=dq,
            gripper_opening=np.clip(gripper_open, 0.0, 1.0),
            ee_pose_left=self._body_pose(self._tcp_body_ids["left"]),
            ee_pose_right=self._body_pose(self._tcp_body_ids["right"]),
            torso_yaw=float(q[spec.TORSO_YAW_ACTION_INDEX]),
            held_items={},
            estop=bool(self._estop),
            timestamp_s=float(getattr(self.env, "common_step_counter", 0)) * float(self.config["physics"].get("dt_s", 0.01)),
        )

    def get_observation(self, stage: int = 1) -> np.ndarray:
        state = self.get_state()
        base_pose = self._body_pose(self._robot.body_names.index(str(self.config["robot"]["base_link"])))
        base_xyz = base_pose[:3]
        target_rel_left = spec.relative_target_local(
            self._targets["left"], state.ee_pose_left[:3], base_xyz, state.torso_yaw
        )
        target_rel_right = spec.relative_target_local(
            self._targets["right"], state.ee_pose_right[:3], base_xyz, state.torso_yaw
        )
        return spec.make_observation(
            joint_pos=state.q,
            joint_vel=state.dq,
            ee_pose_left=state.ee_pose_left,
            ee_pose_right=state.ee_pose_right,
            ee_force_left=self.get_contact_force("left"),
            ee_force_right=self.get_contact_force("right"),
            torso_yaw=state.torso_yaw,
            target_rel_left=target_rel_left,
            target_rel_right=target_rel_right,
            stage=stage,
            gripper_state=state.gripper_opening,
        )

    # ------------------------------------------------------------------
    def _sim_step(self) -> None:
        if hasattr(self.env, "sim") and hasattr(self.env.sim, "step"):
            self.env.sim.step(render=not self.no_video)
        elif hasattr(self.env, "step"):
            self.env.step()
        else:
            raise IsaacNotConfiguredError("Isaac env exposes neither sim.step nor step")

    def command_action(self, action: np.ndarray) -> StepResult:
        self._require_connected()
        if self._estop:
            raise RuntimeError("emergency stop is latched; human reset required")
        a = spec.clip_action(action)
        state = self.get_state()
        limits = np.asarray(self.config["robot"]["joint_position_limits"], dtype=np.float64)
        scales = self.config["robot"]["action_scale"]
        q = state.q.copy()
        q[spec.LIFT_ACTION_INDEX] += float(scales["lift_m_per_unit"]) * a[spec.LIFT_ACTION_INDEX]
        q[spec.TORSO_PITCH_ACTION_INDEX] += float(scales["torso_rad_per_unit"]) * a[spec.TORSO_PITCH_ACTION_INDEX]
        q[spec.TORSO_YAW_ACTION_INDEX] += float(scales["torso_rad_per_unit"]) * a[spec.TORSO_YAW_ACTION_INDEX]
        q[spec.LEFT_ARM_SLICE] += float(scales["arm_rad_per_unit"]) * a[spec.LEFT_ARM_SLICE]
        q[spec.RIGHT_ARM_SLICE] += float(scales["arm_rad_per_unit"]) * a[spec.RIGHT_ARM_SLICE]
        for logical, action_idx in ((spec.LEFT_GRIPPER_INDEX, spec.LEFT_GRIPPER_INDEX),
                                    (spec.RIGHT_GRIPPER_INDEX, spec.RIGHT_GRIPPER_INDEX)):
            opening = (float(a[action_idx]) + 1.0) / 2.0
            q[logical] = limits[logical, 0] + opening * (limits[logical, 1] - limits[logical, 0])
        q = np.clip(q, limits[:, 0], limits[:, 1])

        physical_target = self._np(self._robot.data.joint_pos[0]).reshape(-1).astype(np.float64)
        for logical_id, source_ids in enumerate(self._logical_source_ids):
            for source_id in source_ids:
                physical_target[source_id] = q[logical_id]
        # source ids are indices into joint_names, which preserve articulation order.
        import torch

        self._robot.set_joint_position_target(
            torch.as_tensor(physical_target[None, :], dtype=torch.float32, device=self.device)
        )
        self._sim_step()
        force = self.get_contact_force("right")
        tilt = self.get_tilt_deg()
        self._estop = bool(self._estop or tilt > spec.MAX_TILT_DEG)
        return StepResult(
            observation=self.get_observation(),
            force_vec=force,
            tilt_deg=tilt,
            contact=bool(np.linalg.norm(force) > spec.CONTACT_CLEAR_N),
            events=["estop_latched"] if self._estop else [],
            estop=self._estop,
        )

    def reset(self) -> RobotState:
        self._require_connected()
        self._check_gravity()
        self._estop = False
        self.env.reset()
        for _ in range(int(self.config["physics"]["clean_reset"]["settle_steps"])):
            self._sim_step()
        force = self.get_contact_force("right")
        force_norm = float(np.linalg.norm(force))
        max_force = float(self.config["physics"]["clean_reset"]["max_ee_force_n"])
        if not force_norm < max_force:
            raise RuntimeError(f"Clean Reset failed: |f_ee|={force_norm:.3f} N >= {max_force:.3f} N")
        return self.get_state()

    def get_contact_force(self, arm: str = "right") -> np.ndarray:
        self._require_connected()
        force = self._contact_sensor.data.net_forces_w
        if force is None:
            raise RuntimeError("contact sensor returned no force; refusing blind control")
        arr = self._np(force)
        if arr.ndim == 3:
            ids = self._ft_body_ids["left" if arm == "left" else "right"]
            vec = arr[0, ids, :3].sum(axis=0)
        elif arr.ndim == 2:
            vec = arr[0, :3]
        else:
            raise RuntimeError(f"unexpected net_forces_w shape: {arr.shape}")
        torso_yaw = float(self._logical_q()[0][spec.TORSO_YAW_ACTION_INDEX])
        return spec.world_vector_to_local(vec, torso_yaw)

    def get_tilt_deg(self) -> float:
        self._require_connected()
        pose = self._body_pose(self._tcp_body_ids["right"])
        qx, qy, qz, qw = (float(v) for v in pose[3:7])
        # World +Z vs tool +Z: R[2,2] = 1 - 2(qx^2 + qy^2).
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        return float(np.degrees(np.arccos(np.clip(r22, -1.0, 1.0))))

    def emergency_stop(self, reason: str = "") -> None:
        self._estop = True
        if self._robot is not None:
            import torch

            self._robot.set_joint_velocity_target(
                torch.zeros_like(self._robot.data.joint_vel)
            )

    # High-level Cartesian scripts are Mock-only. Real execution must use the
    # ONNX skill policies; fail explicitly instead of faking motion.
    def move_to(self, target_xyz: Any, arm: str = "right") -> HALActionResult:
        raise NotImplementedError("IsaacLabRobot.move_to is not available: use the ONNX skill policy")

    def grasp(self, object_id: str, arm: str = "left") -> HALActionResult:
        raise NotImplementedError("IsaacLabRobot.grasp is not available: use the ONNX skill policy")

    def pour(self) -> HALActionResult:
        raise NotImplementedError("IsaacLabRobot.pour is not available: use the ONNX skill policy")

    def flip(self) -> HALActionResult:
        raise NotImplementedError("IsaacLabRobot.flip is not available: use the ONNX skill policy")

    def demold(self) -> HALActionResult:
        raise NotImplementedError("IsaacLabRobot.demold is not available: use the ONNX skill policy")

    def place(self, target_xyz: Any, arm: str = "right") -> HALActionResult:
        raise NotImplementedError("IsaacLabRobot.place is not available: use the ONNX skill policy")

    def dispose_waste(self) -> HALActionResult:
        raise NotImplementedError("IsaacLabRobot.dispose_waste is not available: use a station chute policy")

    def home(self) -> HALActionResult:
        self._require_connected()
        if self._estop:
            raise RuntimeError("emergency stop is latched; human reset required")
        target = np.asarray(self.config["robot"]["home_joint_positions"], dtype=np.float64)
        limits = np.asarray(self.config["robot"]["joint_position_limits"], dtype=np.float64)
        target = np.clip(target, limits[:, 0], limits[:, 1])
        physical_target = self._np(self._robot.data.joint_pos[0]).reshape(-1).astype(np.float64)
        for logical_id, source_ids in enumerate(self._logical_source_ids):
            for source_id in source_ids:
                physical_target[source_id] = target[logical_id]
        import torch

        self._robot.set_joint_position_target(
            torch.as_tensor(physical_target[None, :], dtype=torch.float32, device=self.device)
        )
        for _ in range(10):
            self._sim_step()
        return HALActionResult("home", True, "at_home", {"target": target.tolist()})

    def inject_fault(self, kind: str, value: Any = None, count: int = 1) -> None:
        raise IsaacNotConfiguredError("fault injection is forbidden in IsaacLabRobot")

    def close(self) -> None:
        if self._owns_app and self._app is not None:
            try:
                self._app.close()
            finally:
                self._app = None
                self._owns_app = False
        self._connected = False
