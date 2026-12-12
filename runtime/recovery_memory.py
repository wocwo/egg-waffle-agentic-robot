"""Append-only PAEB (Perception-Action-Execution-Backtrack) trace."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from runtime.types import ExecutionReport


class RecoveryMemory:
    """Durable JSONL journal used by the supervisor and VLM context builder."""

    def __init__(self, path: str | Path = "artifacts/paeb_trace.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._count = 0
        self.last_error: str | None = None

    def append(
        self,
        event: str,
        *,
        order_id: str | None = None,
        stage: int | None = None,
        data: dict[str, Any] | None = None,
        outcome: str | None = None,
        recovered: bool | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ts": time.time(),
            "event": str(event),
            "order_id": order_id,
            "stage": stage,
            "outcome": outcome,
            "recovered": recovered,
            "data": data or {},
        }
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), default=str)
        with self._lock:
            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()
                self._count += 1
                self.last_error = None
            except OSError as exc:  # Never let telemetry crash the safety loop.
                self.last_error = str(exc)
        return entry

    def record_execution(
        self,
        report: ExecutionReport,
        *,
        recovery_strategy: str | None = None,
        tool_calls: Iterable[dict[str, Any]] | None = None,
        outcome: str | None = None,
    ) -> dict[str, Any]:
        return self.append(
            "stage_execution",
            order_id=report.order_id,
            stage=int(report.stage),
            data={
                "report": report.to_dict(),
                "recovery_strategy": recovery_strategy,
                "tool_calls": list(tool_calls or []),
            },
            outcome=outcome if outcome is not None else ("success" if report.success else "failure"),
            recovered=bool(report.success),
        )

    def record_rollback(
        self,
        order_id: str,
        from_stage: int,
        reason: str,
        *,
        disposed: bool,
    ) -> dict[str, Any]:
        return self.append(
            "rollback_to_stage2",
            order_id=order_id,
            stage=int(from_stage),
            data={"reason": reason, "dispose_waste": bool(disposed)},
            outcome="retry",
            recovered=False,
        )

    def record_alert(self, code: str, message: str, *, order_id: str | None = None) -> dict[str, Any]:
        return self.append(
            "human_alert",
            order_id=order_id,
            data={"code": code, "message": message},
            outcome="paused",
            recovered=False,
        )

    def tail(self, n: int = 12) -> list[dict[str, Any]]:
        if n <= 0:
            return []
        with self._lock:
            if not self.path.exists():
                return []
            lines = self.path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines[-int(n) :]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.path.exists():
                return []
            lines = self.path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    @property
    def count(self) -> int:
        if self._count:
            return self._count
        return len(self.entries())

    def clear(self) -> None:
        with self._lock:
            self.path.write_text("", encoding="utf-8")
            self._count = 0

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return f"RecoveryMemory(path={str(self.path)!r}, entries={self.count})"
