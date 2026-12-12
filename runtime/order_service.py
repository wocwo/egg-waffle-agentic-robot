"""Deterministic order intake with a 5 s debounce and 3 s dispatch SLA."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from hal import spec
from runtime.types import OrderStatus


@dataclass
class OrderRequest:
    order_id: str
    items: list[str] = field(default_factory=lambda: ["egg_waffle"])
    customer_name: str = "guest"
    order_number: str | None = None
    notes: str = ""
    created_ts: float = field(default_factory=time.time)

    def fingerprint(self) -> str:
        payload = f"{self.order_id}|{'/'.join(self.items)}|{self.customer_name}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "items": list(self.items),
            "customer_name": self.customer_name,
            "order_number": self.order_number,
            "notes": self.notes,
            "created_ts": float(self.created_ts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OrderRequest":
        return cls(
            order_id=str(data["order_id"]),
            items=[str(v) for v in data.get("items", ["egg_waffle"])],
            customer_name=str(data.get("customer_name", "guest")),
            order_number=data.get("order_number"),
            notes=str(data.get("notes", "")),
            created_ts=float(data.get("created_ts", time.time())),
        )


@dataclass
class QueuedOrder:
    request: OrderRequest
    accepted_at: float
    dispatch_deadline: float
    status: OrderStatus = OrderStatus.QUEUED

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.request.to_dict(),
            "accepted_at": float(self.accepted_at),
            "dispatch_deadline": float(self.dispatch_deadline),
            "status": self.status.value,
        }


@dataclass
class SubmitResult:
    accepted: bool
    order_id: str
    reason: str = "accepted"
    debounced: bool = False
    queue_depth: int = 0

    def __bool__(self) -> bool:
        return self.accepted


class OrderService:
    """Single-writer order queue. Thread-safe and deterministic with fake time."""

    def __init__(
        self,
        *,
        debounce_s: float = spec.ORDER_DEBOUNCE_S,
        dispatch_sla_s: float = spec.ORDER_DISPATCH_SLA_S,
        max_queue: int = 32,
    ) -> None:
        if debounce_s < 0 or dispatch_sla_s <= 0:
            raise ValueError("invalid debounce/SLA values")
        self.debounce_s = float(debounce_s)
        self.dispatch_sla_s = float(dispatch_sla_s)
        self.max_queue = int(max_queue)
        self._queue: deque[QueuedOrder] = deque()
        self._last_seen: dict[str, float] = {}
        self._lock = threading.RLock()
        self.last_dispatch_latency_s: float | None = None
        self.sla_violations = 0
        self.accepted_count = 0
        self.debounced_count = 0

    def submit(self, request: OrderRequest | dict[str, Any], *, now: float | None = None) -> SubmitResult:
        if not isinstance(request, OrderRequest):
            request = OrderRequest.from_dict(request)
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if not request.order_id:
                return SubmitResult(False, "", "missing_order_id", queue_depth=len(self._queue))
            # Debounce by order_id: an order cannot be "new" merely because a
            # customer edited an item string inside the 5 s window.
            key = request.order_id
            last = self._last_seen.get(key)
            if last is not None and (now - last) < self.debounce_s:
                self.debounced_count += 1
                return SubmitResult(
                    False,
                    request.order_id,
                    reason=f"debounced:{self.debounce_s:.1f}s",
                    debounced=True,
                    queue_depth=len(self._queue),
                )
            if len(self._queue) >= self.max_queue:
                return SubmitResult(False, request.order_id, "queue_full", queue_depth=len(self._queue))
            self._last_seen[key] = now
            queued = QueuedOrder(
                request=request,
                accepted_at=now,
                dispatch_deadline=now + self.dispatch_sla_s,
            )
            self._queue.append(queued)
            self.accepted_count += 1
            return SubmitResult(True, request.order_id, "accepted", queue_depth=len(self._queue))

    def next(self, *, now: float | None = None) -> QueuedOrder | None:
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._queue:
                return None
            queued = self._queue.popleft()
            latency = max(0.0, now - queued.accepted_at)
            self.last_dispatch_latency_s = latency
            if latency > self.dispatch_sla_s:
                self.sla_violations += 1
                queued.status = OrderStatus.NEEDS_HUMAN
            else:
                queued.status = OrderStatus.IN_PROGRESS
            return queued

    def peek(self) -> QueuedOrder | None:
        with self._lock:
            return self._queue[0] if self._queue else None

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def clear(self) -> None:
        with self._lock:
            self._queue.clear()
            self._last_seen.clear()
