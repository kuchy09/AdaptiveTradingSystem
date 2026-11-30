"""Local paper ledger; records simulated fills and has no broker connection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


class PaperLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, decision: dict, *, simulated_price: float, reason: str = ""):
        if simulated_price <= 0:
            raise ValueError("simulated_price must be positive")
        row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "decision": decision, "simulated_price": simulated_price, "reason": reason}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        return row
