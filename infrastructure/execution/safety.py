"""Fail-closed execution controls and risk sizing primitives."""

from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass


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


@dataclass(frozen=True)
class DemoExecutionConfig:
    """All three switches must be deliberately set before demo submission."""
    enabled: bool = False
    operator_approved: bool = False
    emergency_stop: bool = True
    allowed_symbols: tuple[str, ...] = ("XAUUSD",)
    max_risk_fraction: float = 0.01
    max_total_risk_fraction: float = 0.03
    max_spread_to_atr: float = 0.08
    deviation_points: int = 20
    magic: int = 735021


class ExecutionGateway:
    """Demo-only MT5 gateway. It is inert unless explicitly armed.

    Supply an MT5-compatible API object for controlled integration/testing;
    without one the official MetaTrader5 Python package is imported lazily.
    The gateway refuses non-demo accounts and journals each decision key
    before submission so an ambiguous result cannot be blindly retried.
    """

    def __init__(self, config: DemoExecutionConfig | None = None, *, api=None,
                 journal_path="data/execution/orders.sqlite3"):
        self.config = config or DemoExecutionConfig()
        self.api = api
        self.journal_path = journal_path

    def submit(self, decision=None, *, plan=None, idempotency_key=None, atr=None, reports=()):
        if not self.config.enabled or not self.config.operator_approved or self.config.emergency_stop:
            raise ExecutionDisabledError("Demo execution is disabled, unapproved, or emergency-stopped.")
        if not isinstance(decision, dict) or decision.get("action") not in ("LONG", "SHORT"):
            raise ValueError("Only a directional executive decision can be submitted")
        if not isinstance(plan, dict) or not idempotency_key:
            raise ValueError("A trade plan and idempotency key are required")
        self._journal_path_ready()
        if self._journal_contains(idempotency_key):
            raise ExecutionDisabledError("Duplicate order key already journaled; reconcile before any retry")
        symbol = decision.get("instrument")
        if symbol not in self.config.allowed_symbols:
            raise ExecutionDisabledError("Instrument is not allow-listed")
        risk_fraction = float(plan.get("risk_fraction", 0))
        if not 0 < risk_fraction <= min(self.config.max_risk_fraction, 0.02):
            raise ValueError("Trade risk exceeds the configured limit")
        api = self._api()
        terminal = api.terminal_info()
        account = api.account_info()
        if terminal is None or account is None or not getattr(terminal, "connected", False) or not getattr(terminal, "trade_allowed", False):
            raise ExecutionDisabledError("MT5 terminal is disconnected or trading is unavailable")
        if getattr(account, "trade_mode", None) != getattr(api, "ACCOUNT_TRADE_MODE_DEMO", 0):
            raise ExecutionDisabledError("Only an MT5 demo account is permitted")
        if not api.symbol_select(symbol, True):
            raise RuntimeError("MT5 could not select requested symbol")
        info, tick = api.symbol_info(symbol), api.symbol_info_tick(symbol)
        if info is None or tick is None:
            raise RuntimeError("MT5 did not provide symbol metadata and a current quote")
        from datetime import datetime, timezone
        from infrastructure.mt5_connector import mt5_epoch_to_utc
        server_name = str(getattr(account, "server", "") or "")
        tick_time = mt5_epoch_to_utc(tick.time, server_name=server_name)
        tick_age = (datetime.now(timezone.utc) - tick_time).total_seconds()
        if tick_age > 10 or tick_age < -2:
            raise ExecutionDisabledError("MT5 quote is stale or future-dated")
        side = decision["action"]
        entry = float(tick.ask if side == "LONG" else tick.bid)
        stop, target = float(plan.get("stop", 0)), float(plan.get("target", 0))
        if (not math.isfinite(entry) or not math.isfinite(stop) or not math.isfinite(target)
                or not validate_stop(side, entry, stop)
                or (side == "LONG" and target <= entry) or (side == "SHORT" and target >= entry)):
            raise ValueError("Protective stop/target do not match current quote and direction")
        if not math.isfinite(float(atr)) or atr <= 0 or (float(tick.ask) - float(tick.bid)) / float(atr) > self.config.max_spread_to_atr:
            raise ExecutionDisabledError("Current spread/ATR is invalid or above the execution limit")
        min_stop = float(getattr(info, "trade_stops_level", 0)) * float(info.point)
        if min_stop and (abs(entry - stop) < min_stop or abs(target - entry) < min_stop):
            raise ValueError("Stop or target is inside broker minimum distance")
        context = plan.get("risk_context")
        if not isinstance(context, dict):
            raise ExecutionDisabledError("Current portfolio risk context is required")
        from agents.risk import RiskAgent
        now = datetime.now(timezone.utc)
        margin_level = getattr(account, "margin_level", None)
        used_margin = getattr(account, "margin", None)
        # MT5 commonly reports a zero margin level while no margin is in use.
        # Treat that state as unbounded only when broker margin is also zero.
        if (isinstance(margin_level, (int, float)) and math.isfinite(float(margin_level))
                and float(margin_level) == 0
                and isinstance(used_margin, (int, float)) and math.isfinite(float(used_margin))
                and float(used_margin) == 0):
            margin_level = 1_000_000_000.0
        risk_report = RiskAgent().review(
            reports=[r for r in reports if getattr(r, "agent_id", None) != "risk"],
            instrument=symbol, timeframe=decision.get("timeframe") or "M5",
            equity=float(account.equity), peak_equity=context.get("peak_equity"),
            spread=float(tick.ask) - float(tick.bid), atr=float(atr),
            daily_start_equity=context.get("daily_start_equity"),
            planned_risk_fraction=risk_fraction,
            max_trade_risk_fraction=min(self.config.max_risk_fraction, 0.02),
            open_risk_fraction=context.get("open_risk_fraction"),
            max_total_risk_fraction=self.config.max_total_risk_fraction,
            free_margin=getattr(account, "margin_free", None),
            margin_level=margin_level,
            proposed_side=side, entry=entry, stop=stop,
            account_snapshot_time=now, market_snapshot_time=now, now=now,
        )
        if risk_report.veto:
            raise ExecutionDisabledError("Fresh trade-context risk review vetoed execution: " + risk_report.summary)
        volume = calculate_position_size(
            equity=float(account.equity), risk_fraction=risk_fraction, entry=entry, stop=stop,
            contract_size=float(info.trade_contract_size), volume_step=float(info.volume_step),
            volume_min=float(info.volume_min), volume_max=float(info.volume_max),
        )
        filling = self._filling(api, info)
        request = {
            "action": api.TRADE_ACTION_DEAL, "symbol": symbol, "volume": volume,
            "type": api.ORDER_TYPE_BUY if side == "LONG" else api.ORDER_TYPE_SELL,
            "price": entry, "sl": stop, "tp": target,
            "deviation": self.config.deviation_points, "magic": self.config.magic,
            # Keep comments short ASCII tokens: this broker rejects punctuation
            # and overlength values in the MT5 Python bridge.
            "comment": "ATS" + hashlib.sha256(str(idempotency_key).encode("utf-8")).hexdigest()[:24],
            "type_time": api.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        self._journal_begin(idempotency_key, decision, request)
        try:
            checked = api.order_check(request)
            if checked is None or getattr(checked, "retcode", None) != 0:
                details = repr(checked)
                if checked is None:
                    last_error = getattr(api, "last_error", None)
                    if callable(last_error):
                        details += f"; last_error={last_error()!r}"
                else:
                    details += f"; comment={getattr(checked, 'comment', None)!r}"
                self._journal_finish(idempotency_key, "REJECTED", details)
                raise ExecutionDisabledError(f"Broker precheck rejected the order: {details}")
            result = api.order_send(request)
            code = getattr(result, "retcode", None)
            accepted = {api.TRADE_RETCODE_DONE, api.TRADE_RETCODE_PLACED, api.TRADE_RETCODE_DONE_PARTIAL}
            status = "ACCEPTED" if code in accepted else "UNKNOWN" if result is None else "REJECTED"
            self._journal_finish(idempotency_key, status, repr(result))
            if status != "ACCEPTED":
                raise ExecutionDisabledError(f"MT5 order submission did not confirm execution (status={status})")
            return {"status": status, "retcode": code, "order": getattr(result, "order", None),
                    "deal": getattr(result, "deal", None), "volume": volume, "request": request}
        except Exception:
            # Journal state remains terminal; callers must reconcile unknown outcomes.
            raise

    def _api(self):
        if self.api is not None:
            return self.api
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise ExecutionDisabledError("MetaTrader5 package is not installed") from exc
        self.api = mt5
        return mt5

    @staticmethod
    def _filling(api, info):
        market = getattr(api, "SYMBOL_TRADE_EXECUTION_MARKET", -1)
        if getattr(info, "trade_exemode", None) == market:
            flags = int(getattr(info, "filling_mode", 0))
            if flags & getattr(api, "SYMBOL_FILLING_IOC", 2):
                return api.ORDER_FILLING_IOC
            if flags & getattr(api, "SYMBOL_FILLING_FOK", 1):
                return api.ORDER_FILLING_FOK
            raise ExecutionDisabledError("Symbol has no supported market-order filling policy")
        return api.ORDER_FILLING_RETURN

    def _journal_begin(self, key, decision, request):
        import json, sqlite3
        from pathlib import Path
        path = Path(self.journal_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS execution_orders (idempotency_key TEXT PRIMARY KEY, status TEXT NOT NULL, decision TEXT NOT NULL, request TEXT NOT NULL, result TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
            try:
                db.execute("INSERT INTO execution_orders(idempotency_key,status,decision,request) VALUES(?,?,?,?)",
                           (str(key), "PENDING", json.dumps(decision, sort_keys=True), json.dumps(request, sort_keys=True)))
            except sqlite3.IntegrityError as exc:
                raise ExecutionDisabledError("Duplicate order key already journaled; reconcile before any retry") from exc

    def _journal_path_ready(self):
        import sqlite3
        from pathlib import Path
        path = Path(self.journal_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS execution_orders (idempotency_key TEXT PRIMARY KEY, status TEXT NOT NULL, decision TEXT NOT NULL, request TEXT NOT NULL, result TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")

    def _journal_contains(self, key):
        import sqlite3
        with sqlite3.connect(self.journal_path) as db:
            return db.execute("SELECT 1 FROM execution_orders WHERE idempotency_key=?", (str(key),)).fetchone() is not None

    def _journal_finish(self, key, status, result):
        import sqlite3
        with sqlite3.connect(self.journal_path) as db:
            db.execute("UPDATE execution_orders SET status=?, result=? WHERE idempotency_key=?", (status, result, str(key)))
