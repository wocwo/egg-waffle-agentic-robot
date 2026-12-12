"""Exception-only VLM brain with three local guardrails.

Inputs: two camera views (Base64), ExecutionReport, PAEB history.
Outputs: visual_diagnosis, recovery_strategy, tool_calls.

Guardrail 1: numeric parameter clamping (z clearance + force limit).
Guardrail 2: prepend move_to_safe_corridor before any high-risk action.
Guardrail 3: hard API timeout (>5 s) -> deterministic fallback reasoner.

The VLM never talks to stage sub-agents. The supervisor is the only caller.
"""

from __future__ import annotations

import base64
import json
import math
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from hal import spec
from runtime.types import ExecutionReport

HIGH_RISK_TOOLS = {
    "move_to_pose",
    "grasp",
    "release",
    "place",
    "press",
    "pour",
    "flip",
    "demold",
    "open_iron",
    "close_iron",
}
FORBIDDEN_TOOLS = {"disable_safety", "bypass_force_limit", "set_hard_limit", "estop_override"}
FORCE_ARG_NAMES = ("f_limit", "force_limit", "max_force_n", "force_n")


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clamp(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def _report_dict(report: ExecutionReport | dict[str, Any]) -> dict[str, Any]:
    if isinstance(report, ExecutionReport):
        return report.to_dict()
    return dict(report)


@dataclass
class VLMDecision:
    visual_diagnosis: dict[str, Any]
    recovery_strategy: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    source: str
    degraded: bool = False
    latency_ms: float = 0.0
    guardrail_events: list[str] = field(default_factory=list)
    failure_reason: str | None = None
    model: str | None = None

    @property
    def fallback_used(self) -> bool:
        return self.source == "fallback_reasoner"

    def to_dict(self) -> dict[str, Any]:
        return {
            "visual_diagnosis": self.visual_diagnosis,
            "recovery_strategy": self.recovery_strategy,
            "tool_calls": self.tool_calls,
            "source": self.source,
            "degraded": bool(self.degraded),
            "latency_ms": round(float(self.latency_ms), 2),
            "guardrail_events": list(self.guardrail_events),
            "failure_reason": self.failure_reason,
            "model": self.model,
        }


class FallbackReasoner:
    """Deterministic, conservative policy used on timeout or invalid output."""

    def decide(
        self,
        report: dict[str, Any],
        *,
        reason: str = "fallback",
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        stage = int(report.get("stage", 2) or 2)
        flags = [str(v) for v in report.get("quality_flags", [])]
        contact = report.get("contact", {}) or {}
        force = _as_float(contact.get("force_n", 0.0)) or 0.0
        if force >= 20.0:
            diagnosis = "unexpected contact / force spike"
            strategy = "retreat along reaction force, clear the tool corridor, then reobserve"
            tools = [
                {"name": "move_to_safe_corridor", "arguments": {"z_clearance": 0.16}},
                {"name": "retreat_and_reobserve", "arguments": {"f_limit": 10.0}},
            ]
        elif flags:
            diagnosis = "visual quality defect: " + ", ".join(flags)
            strategy = "dispose waste, return to Stage 2 and re-fetch with clean tools"
            tools = [
                {"name": "move_to_safe_corridor", "arguments": {"z_clearance": 0.18}},
                {"name": "dispose_waste", "arguments": {}},
                {"name": "restart_stage", "arguments": {"stage": 2}},
            ]
        else:
            diagnosis = f"stage {stage} execution exception: {report.get('reason', 'unknown')}"
            strategy = "hold position, clear the workspace, reobserve and retry the stage"
            tools = [
                {"name": "move_to_safe_corridor", "arguments": {"z_clearance": 0.15}},
                {"name": "reobserve", "arguments": {"views": ["head", "left_wrist", "right_wrist"]}},
            ]
        return (
            {"summary": diagnosis, "defects": flags, "confidence": 0.55, "source": "fallback_reasoner"},
            {"summary": strategy, "reason": reason, "safety_first": True},
            tools,
        )


class LocalGuardrails:
    """Three local, non-bypassable safeguards applied after VLM generation."""

    def __init__(
        self,
        *,
        z_clearance_range: tuple[float, float] = spec.Z_CLEARANCE_RANGE,
        f_limit_max: float = spec.CONTROLLED_CONTACT_N,
        high_risk_tools: set[str] | None = None,
        forbidden_tools: set[str] | None = None,
    ) -> None:
        self.z_low, self.z_high = float(z_clearance_range[0]), float(z_clearance_range[1])
        self.f_limit_max = float(f_limit_max)
        self.high_risk_tools = set(high_risk_tools or HIGH_RISK_TOOLS)
        self.forbidden_tools = set(forbidden_tools or FORBIDDEN_TOOLS)

    def apply(
        self,
        tool_calls: list[dict[str, Any]],
        *,
        allowed_tools: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        events: list[str] = []
        sanitized: list[dict[str, Any]] = []
        for call in tool_calls or []:
            if not isinstance(call, dict):
                events.append("dropped:non_dict_tool_call")
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else None
            name = str((function or call).get("name", "")).strip()
            args = (function or call).get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    events.append(f"reset_args:invalid_json:{name}")
                    args = {}
            if not isinstance(args, dict):
                events.append(f"reset_args:not_object:{name}")
                args = {}
            if not name or name in self.forbidden_tools:
                events.append(f"dropped:forbidden:{name or 'empty'}")
                continue
            if allowed_tools is not None and name not in allowed_tools:
                events.append(f"dropped:out_of_scope:{name}")
                continue
            args = dict(args)
            if "z_clearance" in args:
                raw = _as_float(args["z_clearance"])
                if raw is None:
                    events.append(f"reset:z_clearance:{name}")
                    args["z_clearance"] = self.z_low
                else:
                    clamped = _clamp(raw, self.z_low, self.z_high)
                    if not math.isclose(clamped, raw, rel_tol=0, abs_tol=1e-9):
                        events.append(f"clamped:z_clearance:{raw:.3f}->{clamped:.3f}")
                    args["z_clearance"] = clamped
            for key in FORCE_ARG_NAMES:
                if key not in args:
                    continue
                raw = _as_float(args[key])
                if raw is None:
                    events.append(f"reset:{key}:{name}")
                    args[key] = self.f_limit_max
                else:
                    clamped = _clamp(raw, 0.0, self.f_limit_max)
                    if not math.isclose(clamped, raw, rel_tol=0, abs_tol=1e-9):
                        events.append(f"clamped:{key}:{raw:.2f}->{clamped:.2f}")
                    args[key] = clamped
            sanitized.append({"name": name, "arguments": args})

        has_safe = any(c["name"] == "move_to_safe_corridor" for c in sanitized)
        needs_safe = any(c["name"] in self.high_risk_tools for c in sanitized)
        if needs_safe and not has_safe:
            sanitized.insert(
                0,
                {"name": "move_to_safe_corridor", "arguments": {"z_clearance": 0.15}},
            )
            events.append("prepended:move_to_safe_corridor")
        elif has_safe and sanitized and sanitized[0]["name"] != "move_to_safe_corridor":
            safe_call = next(c for c in sanitized if c["name"] == "move_to_safe_corridor")
            sanitized = [safe_call] + [c for c in sanitized if c is not safe_call]
            events.append("reordered:move_to_safe_corridor_first")
        return sanitized, events


class VLMClient:
    def __init__(
        self,
        config_path: str | Path | None = "configs/brain_config.yaml",
        *,
        config: dict[str, Any] | None = None,
        transport: Callable[[dict[str, Any]], Any] | None = None,
        timeout_s: float | None = None,
        brain_mode: str | None = None,
        fallback: FallbackReasoner | None = None,
    ) -> None:
        if config is None:
            path = Path(config_path) if config_path else None
            if path and path.exists():
                with path.open("r", encoding="utf-8") as fh:
                    config = yaml.safe_load(fh) or {}
            else:
                config = {}
        self.config = config or {}
        transport_cfg = self.config.get("transport", {}) or {}
        guard_cfg = self.config.get("guardrails", {}) or {}
        self.timeout_s = float(
            timeout_s if timeout_s is not None else transport_cfg.get("timeout_s", spec.VLM_TIMEOUT_S)
        )
        self.brain_mode = str(brain_mode or self.config.get("brain_mode", "hybrid")).lower()
        if self.brain_mode not in {"rule", "vlm", "hybrid"}:
            raise ValueError("brain_mode must be rule, vlm or hybrid")
        self.primary = dict(self.config.get("primary", {}) or {})
        # Deployment-friendly overrides documented in README.
        if os.environ.get("VLM_BASE_URL"):
            self.primary["base_url"] = os.environ["VLM_BASE_URL"]
        if os.environ.get("VLM_MODEL"):
            self.primary["model"] = os.environ["VLM_MODEL"]
        if os.environ.get("OPENAI_API_KEY") and not os.environ.get(str(self.primary.get("api_key_env", ""))):
            self.primary["api_key_env"] = "OPENAI_API_KEY"
        self.fallback_cfg = dict(self.config.get("fallback", {}) or {})
        self.transport = transport
        self.fallback = fallback or FallbackReasoner()
        z_range = guard_cfg.get("z_clearance_m", list(spec.Z_CLEARANCE_RANGE))
        f_max = float(guard_cfg.get("f_limit_n", [0.0, spec.CONTROLLED_CONTACT_N])[1])
        self.guardrails = LocalGuardrails(
            z_clearance_range=(float(z_range[0]), float(z_range[1])),
            f_limit_max=min(f_max, spec.CONTROLLED_CONTACT_N),
            high_risk_tools=set(guard_cfg.get("prepend_safe_corridor_for", HIGH_RISK_TOOLS)),
            forbidden_tools=set(guard_cfg.get("forbidden_tools", FORBIDDEN_TOOLS)),
        )
        self.last_payload: dict[str, Any] | None = None
        self.last_decision: VLMDecision | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def diagnose(
        self,
        report: ExecutionReport | dict[str, Any],
        *,
        images: dict[str, Any] | list[Any] | None = None,
        paeb_trace: list[dict[str, Any]] | None = None,
        brain_mode: str | None = None,
        allowed_tools: set[str] | None = None,
    ) -> VLMDecision:
        mode = str(brain_mode or self.brain_mode).lower()
        if mode not in {"rule", "vlm", "hybrid"}:
            raise ValueError("brain_mode must be rule, vlm or hybrid")
        report_json = _report_dict(report)
        if mode == "rule":
            decision = self._fallback(report_json, reason="rule_mode", latency_ms=0.0)
            self.last_decision = decision
            return decision

        started = time.monotonic()
        payload = self._build_payload(report_json, images=images, paeb_trace=paeb_trace)
        self.last_payload = payload
        try:
            response, transport_error = self._invoke(payload)
            if transport_error is not None:
                raise RuntimeError(transport_error)
            latency_ms = (time.monotonic() - started) * 1000.0
            parsed = self._parse_response(response)
            if parsed is None:
                raise ValueError("invalid or missing visual_diagnosis/recovery_strategy/tool_calls")
            diagnosis, strategy, calls = parsed
            calls, events = self.guardrails.apply(calls, allowed_tools=allowed_tools)
            if not calls:
                raise ValueError("no safe tool calls survived guardrails")
            decision = VLMDecision(
                visual_diagnosis=diagnosis,
                recovery_strategy=strategy,
                tool_calls=calls,
                source="vlm",
                degraded=False,
                latency_ms=latency_ms,
                guardrail_events=events,
                model=str(self.primary.get("model", "unknown")),
            )
        except Exception as exc:
            latency_ms = (time.monotonic() - started) * 1000.0
            decision = self._fallback(report_json, reason=str(exc), latency_ms=latency_ms)
        self.last_decision = decision
        return decision

    # Alias used by the supervisor.
    generate_decision = diagnose

    def _fallback(self, report_json: dict[str, Any], *, reason: str, latency_ms: float) -> VLMDecision:
        diagnosis, strategy, calls = self.fallback.decide(report_json, reason=reason)
        calls, events = self.guardrails.apply(calls)
        return VLMDecision(
            visual_diagnosis=diagnosis,
            recovery_strategy=strategy,
            tool_calls=calls,
            source="fallback_reasoner",
            degraded=True,
            latency_ms=latency_ms,
            guardrail_events=events,
            failure_reason=reason,
            model="deterministic_fallback",
        )

    # ------------------------------------------------------------------
    # Transport and timeout
    # ------------------------------------------------------------------
    def _invoke(self, payload: dict[str, Any]) -> tuple[Any, str | None]:
        box: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                if self.transport is not None:
                    result = self.transport(payload)
                else:
                    result = self._http_transport(payload)
                box.put(("ok", result))
            except BaseException as exc:  # keep timeout/network trace for fallback reason
                box.put(("err", exc))

        thread = threading.Thread(target=worker, name="vlm-transport", daemon=True)
        thread.start()
        try:
            status, value = box.get(timeout=self.timeout_s)
        except queue.Empty:
            return None, f"vlm_timeout>{self.timeout_s:.2f}s"
        if status == "err":
            return None, f"transport_error:{type(value).__name__}:{value}"
        return value, None

    def _http_transport(self, payload: dict[str, Any]) -> Any:
        key_env = str(self.primary.get("api_key_env", "DASHSCOPE_API_KEY"))
        api_key = os.environ.get(key_env, "")
        base_url = str(self.primary.get("base_url", "")).rstrip("/")
        if not api_key or not base_url:
            raise RuntimeError(f"missing API key {key_env} or base_url")
        body = {
            "model": self.primary.get("model", "qwen3-vl-plus"),
            "messages": payload["messages"],
            "temperature": self.primary.get("temperature", 0.0),
            "max_tokens": self.primary.get("max_tokens", 1200),
            "tools": payload["tools"],
            "tool_choice": {"type": "function", "function": {"name": "report_diagnosis"}},
        }
        request = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} from VLM endpoint") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"VLM endpoint unreachable: {exc.reason}") from exc

    # ------------------------------------------------------------------
    # Input packing
    # ------------------------------------------------------------------
    def _build_payload(
        self,
        report: dict[str, Any],
        *,
        images: dict[str, Any] | list[Any] | None,
        paeb_trace: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        trace_limit = int((self.config.get("inputs", {}) or {}).get("include_paeb_trace_lines", 12))
        image_items: list[tuple[str, str]] = []
        if isinstance(images, dict):
            for name, value in images.items():
                encoded = self._encode_image(value)
                if encoded:
                    image_items.append((str(name), encoded))
        elif isinstance(images, list):
            for idx, value in enumerate(images):
                encoded = self._encode_image(value)
                if encoded:
                    image_items.append((f"view_{idx}", encoded))
        image_items = image_items[:2]
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Diagnose the exception. Return visual_diagnosis, recovery_strategy and "
                    "tool_calls. Never exceed 45 N or bypass SafetyReflex.\n"
                    f"ExecutionReport:\n{json.dumps(report, ensure_ascii=False, separators=(',', ':'))}\n"
                    f"PAEB tail:\n{json.dumps((paeb_trace or [])[-trace_limit:], ensure_ascii=False, default=str)}"
                ),
            }
        ]
        for name, b64 in image_items:
            content.append({"type": "text", "text": f"view={name}"})
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}}
            )
        return {
            "messages": [
                {
                    "role": "system",
                    "content": str(
                        (self.config.get("prompts", {}) or {}).get(
                            "system",
                            "Return only the required tool-call JSON.",
                        )
                    ),
                },
                {"role": "user", "content": content},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "report_diagnosis",
                        "description": "Structured exception diagnosis and bounded recovery tools.",
                        "parameters": {
                            "type": "object",
                            "required": ["visual_diagnosis", "recovery_strategy", "tool_calls"],
                            "properties": {
                                "visual_diagnosis": {"type": "object"},
                                "recovery_strategy": {"type": "object"},
                                "tool_calls": {"type": "array", "items": {"type": "object"}},
                            },
                        },
                    },
                }
            ],
        }

    def _encode_image(self, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            path = Path(value)
            if path.exists():
                raw = path.read_bytes()
            else:
                return value  # already base64
        elif isinstance(value, (bytes, bytearray)):
            raw = bytes(value)
        else:
            try:
                import io

                from PIL import Image

                image = value if hasattr(value, "save") else Image.fromarray(value)
                buffer = io.BytesIO()
                quality = int((self.config.get("transport", {}) or {}).get("jpeg_quality", 82))
                image.convert("RGB").save(buffer, format="JPEG", quality=quality)
                raw = buffer.getvalue()
            except Exception:
                return None
        return base64.b64encode(raw).decode("ascii")

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------
    def _parse_response(
        self, response: Any
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | None:
        data = response
        if isinstance(response, str):
            try:
                data = json.loads(response)
            except json.JSONDecodeError:
                return None
        if not isinstance(data, dict):
            return None
        if "choices" in data:
            try:
                message = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                return None
            calls = message.get("tool_calls") or []
            if calls:
                raw = calls[0].get("function", {}).get("arguments", "{}")
                try:
                    data = json.loads(raw) if isinstance(raw, str) else raw
                except json.JSONDecodeError:
                    return None
            else:
                content = message.get("content", "")
                try:
                    data = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    return None
        if not isinstance(data, dict):
            return None
        diagnosis = data.get("visual_diagnosis")
        strategy = data.get("recovery_strategy")
        calls_raw = data.get("tool_calls")
        if not isinstance(diagnosis, dict) or not isinstance(strategy, dict) or not isinstance(calls_raw, list):
            return None
        normalized_calls: list[dict[str, Any]] = []
        for call in calls_raw:
            if not isinstance(call, dict):
                continue
            if "function" in call and isinstance(call["function"], dict):
                fn = call["function"]
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = {}
                normalized_calls.append({"name": str(fn.get("name", "")), "arguments": args})
            else:
                args = call.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = {}
                normalized_calls.append({"name": str(call.get("name", "")), "arguments": args})
        return diagnosis, strategy, normalized_calls
