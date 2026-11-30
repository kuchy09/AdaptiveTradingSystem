"""Phase 7 gates; this module cannot connect to or send orders to MT5."""

from __future__ import annotations

import math


class ExecutionDisabledError(RuntimeError):
    pass


def validate_stop(side: str, entry: float, stop: float) -> bool:
    if side not in ("LONG", "SHORT") or entry <= 0 or stop <= 0:
        return False
    return stop < entry if side == "LONG" else stop > entry


def calculate_position_size(*, equity: float, risk_fraction: float, entry: float,
                            stop: float, contract_size: float, volume_step: float,
                            volume_min: float, volume_max: float) -> float:
    if equity <= 0 or not 0 < risk_fraction <= 0.02 or entry <= 0 or stop <= 0:
        raise ValueError("Invalid equity, risk, entry or stop")
    if contract_size <= 0 or volume_step <= 0 or volume_min <= 0 or volume_max < volume_min:
        raise ValueError("Invalid instrument volume metadata")
    distance = abs(entry - stop)
    if distance == 0:
        raise ValueError("Stop distance must be positive")
    raw = equity * risk_fraction / (distance * contract_size)
    rounded = math.floor(raw / volume_step) * volume_step
    if rounded < volume_min:
        raise ValueError("Calculated volume is below broker minimum")
    return min(rounded, volume_max)


class ExecutionGateway:
    """Fail-closed placeholder. Actual MT5 order methods do not exist here."""

    def __init__(self):
        self.enabled = False
        self.emergency_stop = True

    def submit(self, *_args, **_kwargs):
        raise ExecutionDisabledError("Execution is intentionally disabled; no order gateway is implemented.")
