"""Station-side services and quality perception.

These are intentionally **not** part of ``BaseRobot``. The robot owns joints,
contacts and physical primitives; the station owns customer announcements,
order completion and food-quality inspection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from hal.base_robot import BaseRobot
from runtime.types import WorldState


class StationServiceError(RuntimeError):
    pass


@dataclass
class StationActionResult:
    action: str
    success: bool
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class StationServices(ABC):
    """Non-robot station I/O interface used by the supervisor only."""

    @abstractmethod
    def call_customer(self, order_number: str) -> StationActionResult:
        """Announce an order at the serving counter / speaker."""

    @abstractmethod
    def complete_order(self, order_id: str) -> StationActionResult:
        """Mark the order complete and release the serving slot."""

    @abstractmethod
    def dispose_waste(self, order_id: str) -> StationActionResult:
        """Route a rejected product to the waste chute and reset the tool."""

    @abstractmethod
    def reset(self) -> StationActionResult:
        """Reset station-side order state."""


class MockStationServices(StationServices):
    def __init__(self) -> None:
        self.announcements: list[str] = []
        self.completed_orders: list[str] = []
        self.disposed_waste = 0
        self.reset_count = 0

    def call_customer(self, order_number: str) -> StationActionResult:
        self.announcements.append(str(order_number))
        return StationActionResult("call_customer", True, "announced", {"order_number": order_number})

    def complete_order(self, order_id: str) -> StationActionResult:
        self.completed_orders.append(str(order_id))
        return StationActionResult("complete_order", True, "completed", {"order_id": order_id})

    def dispose_waste(self, order_id: str) -> StationActionResult:
        self.disposed_waste += 1
        return StationActionResult("dispose_waste", True, "waste_disposed", {"order_id": order_id})

    def reset(self) -> StationActionResult:
        self.reset_count += 1
        return StationActionResult("reset", True, "station_reset")


class IsaacStationServices(StationServices):
    """Station services backed by Isaac Lab event/audio hooks.

    A concrete Isaac environment must provide the two callbacks; silently
    pretending to announce or complete an order would create a fake PASS.
    """

    def __init__(
        self,
        *,
        env: Any = None,
        announce_callback: Callable[[str], Any] | None = None,
        complete_callback: Callable[[str], Any] | None = None,
        dispose_callback: Callable[[str], Any] | None = None,
        reset_callback: Callable[[], Any] | None = None,
    ) -> None:
        if announce_callback is None or complete_callback is None or dispose_callback is None:
            raise StationServiceError(
                "IsaacStationServices requires announce_callback, complete_callback and dispose_callback "
                "provided by the lab_shop.usda event/audio layer"
            )
        self.env = env
        self.announce_callback = announce_callback
        self.complete_callback = complete_callback
        self.dispose_callback = dispose_callback
        self.reset_callback = reset_callback

    def call_customer(self, order_number: str) -> StationActionResult:
        result = self.announce_callback(str(order_number))
        if result is False:
            raise StationServiceError(f"announcement rejected for order {order_number}")
        return StationActionResult("call_customer", True, "announced", {"result": result})

    def complete_order(self, order_id: str) -> StationActionResult:
        result = self.complete_callback(str(order_id))
        if result is False:
            raise StationServiceError(f"order completion rejected for {order_id}")
        return StationActionResult("complete_order", True, "completed", {"result": result})

    def dispose_waste(self, order_id: str) -> StationActionResult:
        result = self.dispose_callback(str(order_id))
        if result is False:
            raise StationServiceError(f"waste disposal rejected for {order_id}")
        return StationActionResult("dispose_waste", True, "waste_disposed", {"result": result})

    def reset(self) -> StationActionResult:
        if self.reset_callback is not None:
            self.reset_callback()
        return StationActionResult("reset", True, "station_reset")


class RealStationServices(StationServices):
    """Fail-closed real station adapter with explicit vendor callbacks."""

    def __init__(
        self,
        *,
        announce_callback: Callable[[str], Any] | None = None,
        complete_callback: Callable[[str], Any] | None = None,
        dispose_callback: Callable[[str], Any] | None = None,
        reset_callback: Callable[[], Any] | None = None,
    ) -> None:
        if announce_callback is None or complete_callback is None or dispose_callback is None:
            raise StationServiceError(
                "RealStationServices requires vendor announce/complete callbacks; "
                "refusing to fake customer service"
            )
        self.announce_callback = announce_callback
        self.complete_callback = complete_callback
        self.dispose_callback = dispose_callback
        self.reset_callback = reset_callback

    def call_customer(self, order_number: str) -> StationActionResult:
        result = self.announce_callback(str(order_number))
        return StationActionResult("call_customer", result is not False, "announced", {"result": result})

    def complete_order(self, order_id: str) -> StationActionResult:
        result = self.complete_callback(str(order_id))
        return StationActionResult("complete_order", result is not False, "completed", {"result": result})

    def dispose_waste(self, order_id: str) -> StationActionResult:
        result = self.dispose_callback(str(order_id))
        return StationActionResult("dispose_waste", result is not False, "waste_disposed", {"result": result})

    def reset(self) -> StationActionResult:
        if self.reset_callback is not None:
            self.reset_callback()
        return StationActionResult("reset", True, "station_reset")


@dataclass
class QualityReport:
    flags: list[str] = field(default_factory=list)
    completeness: float = 1.0
    confidence: float = 1.0
    source: str = "unknown"
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.flags and self.completeness >= 0.95


class QualityOracle(ABC):
    @abstractmethod
    def inspect(
        self,
        *,
        order_id: str,
        stage: int,
        robot: BaseRobot,
        world: WorldState,
        images: dict[str, Any] | None = None,
    ) -> QualityReport:
        """Return a quality report for the current food/tool state."""


class MockQualityOracle(QualityOracle):
    def __init__(self) -> None:
        self._defects: deque[str] = deque()
        self.history: list[QualityReport] = []

    def inject_defect(self, defect: str) -> None:
        self._defects.append(str(defect))

    def inspect(
        self,
        *,
        order_id: str,
        stage: int,
        robot: BaseRobot,
        world: WorldState,
        images: dict[str, Any] | None = None,
    ) -> QualityReport:
        flags = [self._defects.popleft()] if self._defects else []
        report = QualityReport(
            flags=flags,
            completeness=1.0 if not flags else 0.62,
            confidence=0.99,
            source="mock_quality_oracle",
            evidence={"order_id": order_id, "stage": stage, "images": bool(images)},
        )
        self.history.append(report)
        return report


class IsaacQualityOracle(QualityOracle):
    """Vision quality oracle for head + wrist images.

    ``image_provider`` must return a dict with head/left_wrist/right_wrist
    arrays. A VLM client and a real image provider are mandatory; there is no
    image-less fallback because that would turn VLM QC into a fake PASS.
    """

    def __init__(
        self,
        *,
        image_provider: Callable[[WorldState], dict[str, Any]] | None = None,
        vlm_client: Any = None,
        max_force_n: float = 45.0,
    ) -> None:
        if image_provider is None or vlm_client is None:
            raise StationServiceError(
                "IsaacQualityOracle requires image_provider and vlm_client; "
                "headless training may disable cameras, but runtime QC cannot"
            )
        self.image_provider = image_provider
        self.vlm_client = vlm_client
        self.max_force_n = float(max_force_n)

    def inspect(
        self,
        *,
        order_id: str,
        stage: int,
        robot: BaseRobot,
        world: WorldState,
        images: dict[str, Any] | None = None,
    ) -> QualityReport:
        views = images if images is not None else self.image_provider(world)
        if not views:
            raise StationServiceError("quality inspection received no camera views")
        from runtime.types import ExecutionReport

        report = ExecutionReport(order_id=order_id, stage=int(stage), success=True)
        decision = self.vlm_client.diagnose(report, images=views, paeb_trace=[])
        if decision.degraded or decision.source == "fallback_reasoner":
            raise StationServiceError(
                "VLM quality inspection degraded; refusing to mark food as passed without visual evidence"
            )
        diagnosis = decision.visual_diagnosis or {}
        raw_flags = diagnosis.get("defects", []) or []
        flags = [str(v) for v in raw_flags]
        completeness = float(diagnosis.get("completeness", 1.0 if not flags else 0.5))
        return QualityReport(
            flags=flags,
            completeness=float(np.clip(completeness, 0.0, 1.0)),
            confidence=float(diagnosis.get("confidence", 0.5)),
            source=f"vlm:{decision.source}",
            evidence={"views": list(views), "guardrails": decision.guardrail_events},
        )


class SimulationQualityOracle(QualityOracle):
    """Zero-camera quality oracle using simulator ground truth.

    This is the default for ``no_video=True``: no RTX camera is created, and
    quality flags/completeness are read from the task's simulator metadata.
    It is explicitly a simulation oracle, never a real-camera substitute.
    """

    def __init__(self, *, default_completeness: float = 1.0, pass_threshold: float = 0.95) -> None:
        self.default_completeness = float(default_completeness)
        self.pass_threshold = float(pass_threshold)
        self.history: list[QualityReport] = []

    def inspect(
        self,
        *,
        order_id: str,
        stage: int,
        robot: BaseRobot,
        world: WorldState,
        images: dict[str, Any] | None = None,
    ) -> QualityReport:
        sensors = world.sensors or {}
        raw_flags = sensors.get("quality_flags") or world.quality_flags or []
        flags = [str(v) for v in raw_flags]
        completeness = float(sensors.get("completeness", self.default_completeness))
        report = QualityReport(
            flags=flags,
            completeness=max(0.0, min(1.0, completeness)),
            confidence=1.0,
            source="simulation_ground_truth",
            evidence={"order_id": order_id, "stage": stage, "no_video": True},
        )
        self.history.append(report)
        return report


class RealQualityOracle(IsaacQualityOracle):
    """Real camera + VLM quality oracle; same strict input contract."""
