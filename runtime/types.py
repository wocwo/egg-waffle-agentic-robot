"""Runtime data contracts shared by supervisor, stages and HAL adapters."""

from __future__ import annotations

import copy
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any

from hal import spec


class Stage(IntEnum):
    STAGE1_INTAKE = 1
    STAGE2_FETCH = 2
    STAGE3_COOK = 3
    STAGE4_PACK = 4
    STAGE5_SERVE = 5


class OrderStatus(str, Enum):
    RECEIVED = "received"
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    WAITING_PICKUP = "waiting_pickup"
    COMPLETED = "completed"
    ROLLED_BACK = "rolled_back"
    PAUSED = "paused"
    NEEDS_HUMAN = "needs_human"
    FAILED = "failed"


class SafetyMode(str, Enum):
    FREE_MOVE = "FREE_MOVE"
    CONTROLLED_CONTACT = "CONTROLLED_CONTACT"
    HARD_LIMIT = "HARD_LIMIT"


@dataclass
class ContactDiag:
    force_n: float = 0.0
    force_vec: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tilt_deg: float = 0.0
    is_contact: bool = False
    mode: SafetyMode = SafetyMode.FREE_MOVE
    status: str = "OK"
    recoverable: bool = True
    timestamp_s: float = field(default_factory=time.time)

    @property
    def force_norm(self) -> float:
        return float(self.force_n)

    def to_dict(self) -> dict[str, Any]:
        return {
            "force_n": round(float(self.force_n), 4),
            "force_vec": [round(float(v), 6) for v in self.force_vec],
            "tilt_deg": round(float(self.tilt_deg), 3),
            "is_contact": bool(self.is_contact),
            "mode": self.mode.value,
            "status": str(self.status),
            "recoverable": bool(self.recoverable),
            "timestamp_s": float(self.timestamp_s),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContactDiag":
        raw_mode = data.get("mode", SafetyMode.FREE_MOVE.value)
        try:
            mode = SafetyMode(raw_mode)
        except ValueError:
            mode = SafetyMode.FREE_MOVE
        vec = tuple(float(v) for v in data.get("force_vec", (0.0, 0.0, 0.0)))
        return cls(
            force_n=float(data.get("force_n", 0.0)),
            force_vec=vec,  # type: ignore[arg-type]
            tilt_deg=float(data.get("tilt_deg", 0.0)),
            is_contact=bool(data.get("is_contact", False)),
            mode=mode,
            status=str(data.get("status", "OK")),
            recoverable=bool(data.get("recoverable", True)),
            timestamp_s=float(data.get("timestamp_s", time.time())),
        )


QUALITY_FAILURE_CODES = {
    "undercooked",
    "burnt",
    "damaged",
    "product_dropped",
    "dropped",
    "deformed",
    "foreign_object",
}


@dataclass
class ExecutionReport:
    """Structured result of one stage execution, sent to the VLM on exception."""

    order_id: str
    stage: int
    success: bool
    reason: str = ""
    quality_flags: list[str] = field(default_factory=list)
    contact: ContactDiag = field(default_factory=ContactDiag)
    actions: list[dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0
    policy_id: str = "scripted"
    vlm_invoked: bool = False
    retries: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    report_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_s: float = field(default_factory=time.time)

    @property
    def stage_enum(self) -> Stage:
        return Stage(int(self.stage))

    @property
    def is_quality_failure(self) -> bool:
        return any(str(flag).lower() in QUALITY_FAILURE_CODES for flag in self.quality_flags)

    @property
    def needs_vlm(self) -> bool:
        return (not self.success) or self.is_quality_failure or bool(self.contact.status not in ("OK", "CONTACT_OK"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "order_id": self.order_id,
            "stage": int(self.stage),
            "stage_name": spec.STAGE_NAMES.get(int(self.stage), "unknown"),
            "success": bool(self.success),
            "reason": str(self.reason),
            "quality_flags": list(self.quality_flags),
            "contact": self.contact.to_dict(),
            "actions": copy.deepcopy(self.actions),
            "duration_s": round(float(self.duration_s), 4),
            "policy_id": str(self.policy_id),
            "vlm_invoked": bool(self.vlm_invoked),
            "retries": int(self.retries),
            "metrics": copy.deepcopy(self.metrics),
            "timestamp_s": float(self.timestamp_s),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExecutionReport":
        return cls(
            order_id=str(data.get("order_id", "")),
            stage=int(data.get("stage", 1)),
            success=bool(data.get("success", False)),
            reason=str(data.get("reason", "")),
            quality_flags=[str(v) for v in data.get("quality_flags", [])],
            contact=ContactDiag.from_dict(data.get("contact", {})),
            actions=copy.deepcopy(data.get("actions", [])),
            duration_s=float(data.get("duration_s", 0.0)),
            policy_id=str(data.get("policy_id", "scripted")),
            vlm_invoked=bool(data.get("vlm_invoked", False)),
            retries=int(data.get("retries", 0)),
            metrics=copy.deepcopy(data.get("metrics", {})),
            report_id=str(data.get("report_id", uuid.uuid4().hex[:12])),
            timestamp_s=float(data.get("timestamp_s", time.time())),
        )


@dataclass
class StageResult:
    stage: Stage
    report: ExecutionReport
    data: dict[str, Any] = field(default_factory=dict)
    retryable: bool = True

    @property
    def success(self) -> bool:
        return self.report.success

    @property
    def rollback_to_stage2(self) -> bool:
        return int(self.stage) in (3, 4) and self.report.is_quality_failure


@dataclass
class WorldState:
    """The single live sensor-truth blackboard owned by the supervisor.

    Stage agents receive immutable snapshots and return ExecutionReports. They
    must never mutate this object directly and never talk to each other.
    """

    sensors: dict[str, Any] = field(default_factory=dict)
    robot_pose: dict[str, Any] = field(default_factory=dict)
    contact: ContactDiag = field(default_factory=ContactDiag)
    order_id: str | None = None
    order_number: str | None = None
    customer_present: bool = False
    stage: Stage = Stage.STAGE1_INTAKE
    status: OrderStatus = OrderStatus.RECEIVED
    held_items: dict[str, str] = field(default_factory=dict)
    quality_flags: list[str] = field(default_factory=list)
    consecutive_failures: int = 0
    paused: bool = False
    alerts: list[dict[str, Any]] = field(default_factory=list)
    version: int = 0
    last_update_ts: float = field(default_factory=time.time)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def update(self, **kwargs: Any) -> "WorldState":
        with self._lock:
            allowed = {
                "sensors",
                "robot_pose",
                "contact",
                "order_id",
                "order_number",
                "customer_present",
                "stage",
                "status",
                "held_items",
                "quality_flags",
                "consecutive_failures",
                "paused",
                "alerts",
            }
            unknown = set(kwargs) - allowed
            if unknown:
                raise KeyError(f"unknown WorldState fields: {sorted(unknown)}")
            for key, value in kwargs.items():
                setattr(self, key, value)
            self.version += 1
            self.last_update_ts = time.time()
            return self

    def update_sensors(
        self,
        *,
        contact: ContactDiag | None = None,
        sensors: dict[str, Any] | None = None,
        robot_pose: dict[str, Any] | None = None,
        held_items: dict[str, str] | None = None,
    ) -> "WorldState":
        with self._lock:
            if contact is not None:
                self.contact = contact
            if sensors is not None:
                self.sensors = copy.deepcopy(sensors)
            if robot_pose is not None:
                self.robot_pose = copy.deepcopy(robot_pose)
            if held_items is not None:
                self.held_items = dict(held_items)
            self.version += 1
            self.last_update_ts = time.time()
            return self

    def add_alert(self, code: str, message: str, severity: str = "warning") -> None:
        with self._lock:
            self.alerts.append(
                {
                    "code": str(code),
                    "message": str(message),
                    "severity": str(severity),
                    "timestamp_s": time.time(),
                }
            )
            self.version += 1

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe copy for logs, VLM input and stage handoff."""
        with self._lock:
            return {
                "order_id": self.order_id,
                "order_number": self.order_number,
                "customer_present": bool(self.customer_present),
                "stage": int(self.stage),
                "stage_name": self.stage.name,
                "status": self.status.value,
                "sensors": copy.deepcopy(self.sensors),
                "robot_pose": copy.deepcopy(self.robot_pose),
                "contact": self.contact.to_dict(),
                "held_items": dict(self.held_items),
                "quality_flags": list(self.quality_flags),
                "consecutive_failures": int(self.consecutive_failures),
                "paused": bool(self.paused),
                "alerts": copy.deepcopy(self.alerts),
                "version": int(self.version),
                "last_update_ts": float(self.last_update_ts),
            }

    def to_dict(self) -> dict[str, Any]:
        return self.snapshot()
