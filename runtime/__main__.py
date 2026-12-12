"""Minimal local supervisor demo.

    python -m runtime --brain_mode rule --orders 1
    python -m runtime --brain_mode hybrid --drop 1

``vlm`` / ``hybrid`` only invoke the network on an exception or visual QC. With
no API key the client degrades seamlessly to the deterministic FallbackReasoner.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hal.mock_robot import MockRobot
from runtime.order_service import OrderRequest
from runtime.recovery_memory import RecoveryMemory
from runtime.station_services import MockQualityOracle, MockStationServices
from runtime.supervisor import Supervisor
from runtime.vlm_client import VLMClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain_mode", choices=["rule", "vlm", "hybrid"], default="rule")
    parser.add_argument("--orders", type=int, default=1)
    parser.add_argument("--drop", type=int, default=0, help="inject N product drops")
    parser.add_argument("--trace", default="artifacts/paeb_trace.jsonl")
    parser.add_argument("--config", default="configs/brain_config.yaml")
    args = parser.parse_args()

    robot = MockRobot()
    if args.drop > 0:
        robot.inject_fault("product_dropped", count=args.drop)
    vlm = VLMClient(args.config, brain_mode=args.brain_mode)
    supervisor = Supervisor(
        robot,
        memory=RecoveryMemory(args.trace),
        vlm_client=vlm,
        station_services=MockStationServices(),
        quality_oracle=MockQualityOracle(),
    )
    results = []
    for idx in range(max(1, args.orders)):
        result = supervisor.process_order(OrderRequest(f"DEMO-{idx + 1:03d}"), now=float(idx))
        results.append(None if result is None else result.to_dict())
        if supervisor.paused:
            break
    print(
        json.dumps(
            {
                "brain_mode": args.brain_mode,
                "paused": supervisor.paused,
                "human_alert": supervisor.human_alert,
                "results": results,
                "trace": str(supervisor.memory.path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if supervisor.paused:
        sys.exit(2)


if __name__ == "__main__":
    main()
