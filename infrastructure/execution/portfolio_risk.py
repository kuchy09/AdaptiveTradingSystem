"""Persistent, fail-closed portfolio baselines and MT5 open-position risk."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timezone
import hashlib
import math
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo


class RiskStateUnavailable(RuntimeError):
    pass


class RiskStateStore:
    """Keep account high-water equity and daily baseline in ignored local SQLite.

    First observation is intentionally untrusted. An operator must seed the
    historical peak and current-day starting equity from a verified source.
    Daily rollover remains trusted only when monitoring straddles the configured
    local midnight within the allowed sampling window.
    """

    def __init__(self, path="data/execution/risk_state.sqlite3", *, timezone_name="Africa/Nairobi",
                 rollover_tolerance_seconds=120, max_sample_gap_seconds=90):
        self.path = Path(path)
        self.zone = ZoneInfo(timezone_name)
        self.rollover_tolerance_seconds = rollover_tolerance_seconds
        self.max_sample_gap_seconds = max_sample_gap_seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS portfolio_risk_state (
                account_key TEXT PRIMARY KEY, peak_equity REAL NOT NULL,
                daily_start_equity REAL NOT NULL, local_day TEXT NOT NULL,
                last_equity REAL NOT NULL, last_seen_utc TEXT NOT NULL,
                trusted INTEGER NOT NULL, trust_note TEXT NOT NULL)""")

    def seed(self, *, account_key, peak_equity, daily_start_equity, current_equity,
             now=None, source_note=None, operator_confirmed=False):
        now = now or datetime.now(timezone.utc)
        if not operator_confirmed:
            raise RiskStateUnavailable("Risk baselines require explicit operator confirmation")
        values = (peak_equity, daily_start_equity, current_equity)
        if (not account_key or now.tzinfo is None or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in values)):
            raise ValueError("Account key and positive finite verified equity values are required")
        if peak_equity < current_equity:
            raise ValueError("Verified peak equity cannot be below current equity")
        note = (source_note or "operator verified").strip()[:200]
        with sqlite3.connect(self.path) as db:
            db.execute("""INSERT INTO portfolio_risk_state VALUES(?,?,?,?,?,?,1,?)
                ON CONFLICT(account_key) DO UPDATE SET peak_equity=excluded.peak_equity,
                daily_start_equity=excluded.daily_start_equity, local_day=excluded.local_day,
                last_equity=excluded.last_equity,last_seen_utc=excluded.last_seen_utc,
                trusted=1,trust_note=excluded.trust_note""",
                       (account_key, float(peak_equity), float(daily_start_equity),
                        now.astimezone(self.zone).date().isoformat(), float(current_equity),
                        now.astimezone(timezone.utc).isoformat(), note))

    def observe(self, *, account_key, equity, now=None):
        now = now or datetime.now(timezone.utc)
        if (not account_key or now.tzinfo is None or isinstance(equity, bool)
                or not isinstance(equity, (int, float)) or not math.isfinite(equity) or equity <= 0):
            raise ValueError("Account key and positive current equity are required")
        utc = now.astimezone(timezone.utc)
        day = now.astimezone(self.zone).date().isoformat()
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT peak_equity,daily_start_equity,local_day,last_equity,last_seen_utc,trusted,trust_note FROM portfolio_risk_state WHERE account_key=?", (account_key,)).fetchone()
            if row is None:
                db.execute("INSERT INTO portfolio_risk_state VALUES(?,?,?,?,?,?,0,?)",
                           (account_key, equity, equity, day, equity, utc.isoformat(),
                            "unseeded: verified historical peak and daily start required"))
                return {"peak_equity": float(equity), "daily_start_equity": float(equity),
                        "trusted": False, "reason": "unseeded_risk_baseline"}
            peak, daily_start, prior_day, last_equity, last_seen, trusted, note = row
            previous_seen = datetime.fromisoformat(last_seen)
            sample_gap = (utc - previous_seen.astimezone(timezone.utc)).total_seconds()
            if day == prior_day and (sample_gap < 0 or sample_gap > self.max_sample_gap_seconds):
                trusted = 0
                note = "risk baseline untrusted: portfolio monitor sampling gap exceeded limit"
            if prior_day != day:
                previous = previous_seen
                boundary = datetime.combine(now.astimezone(self.zone).date(), time.min, self.zone).astimezone(timezone.utc)
                before_gap = abs((boundary - previous).total_seconds())
                after_gap = abs((utc - boundary).total_seconds())
                if before_gap <= self.rollover_tolerance_seconds and after_gap <= self.rollover_tolerance_seconds and trusted:
                    daily_start = last_equity
                    note = "daily baseline captured across monitored local midnight"
                else:
                    trusted = 0
                    note = "daily baseline untrusted: monitor did not cover local midnight"
                    daily_start = equity
            peak = max(float(peak), float(equity))
            db.execute("UPDATE portfolio_risk_state SET peak_equity=?,daily_start_equity=?,local_day=?,last_equity=?,last_seen_utc=?,trusted=?,trust_note=? WHERE account_key=?",
                       (peak, daily_start, day, float(equity), utc.isoformat(), int(bool(trusted)), note, account_key))
            return {"peak_equity": peak, "daily_start_equity": float(daily_start),
                    "trusted": bool(trusted), "reason": note}


@dataclass(frozen=True)
class OpenRiskResult:
    fraction: float
    position_count: int
    unresolved_positions: int
    missing_stop_positions: int = 0
    calculation_failed_positions: int = 0


def calculate_open_risk_fraction(positions, *, equity, calc_profit):
    """Calculate stop-loss risk in account currency; unresolved positions veto."""
    try:
        equity = float(equity)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("equity must be positive and finite") from exc
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("equity must be positive")
    total = 0.0
    missing_stop = calculation_failed = 0
    for position in positions:
        try:
            stop = float(position.get("stop_loss") or 0)
        except (TypeError, ValueError, OverflowError):
            stop = 0.0
        if stop <= 0:
            missing_stop += 1
            continue
        try:
            pnl_at_stop = calc_profit(position, stop)
            pnl_at_stop = float(pnl_at_stop) if pnl_at_stop is not None else None
        except Exception:
            calculation_failed += 1
            continue
        if pnl_at_stop is None or not math.isfinite(pnl_at_stop):
            calculation_failed += 1
            continue
        total += max(0.0, -pnl_at_stop)
    unresolved = missing_stop + calculation_failed
    if unresolved:
        # 1.0 is an internal veto sentinel, not a measured exposure estimate.
        return OpenRiskResult(1.0, len(positions), unresolved, missing_stop, calculation_failed)
    return OpenRiskResult(total / equity, len(positions), 0, 0, 0)


def account_fingerprint(server, login):
    """Stable local account key without persisting the broker login number."""
    digest = hashlib.sha256(f"{server}\0{login}".encode("utf-8")).hexdigest()
    return digest


class MT5PortfolioRiskSource:
    """Get live risk inputs from the read-only MT5 connector and local store."""

    def __init__(self, connector, store):
        self.connector, self.store = connector, store

    def snapshot(self, *, now=None):
        from infrastructure import mt5_connector
        mt5 = mt5_connector.mt5
        account = mt5.account_info()
        if account is None:
            raise RiskStateUnavailable("MT5 account snapshot is unavailable")
        positions = mt5.positions_get()
        if positions is None:
            raise RiskStateUnavailable("MT5 positions snapshot is unavailable")
        normalized = []
        for position in positions:
            side = "LONG" if position.type == mt5.POSITION_TYPE_BUY else "SHORT"
            normalized.append({"symbol": position.symbol, "side": side,
                               "volume": float(position.volume), "entry": float(position.price_open),
                               "stop_loss": float(position.sl or 0)})

        def calc(position, stop):
            order_type = mt5.ORDER_TYPE_BUY if position["side"] == "LONG" else mt5.ORDER_TYPE_SELL
            value = mt5.order_calc_profit(order_type, position["symbol"], position["volume"],
                                          position["entry"], stop)
            return None if value is None else float(value)

        exposure = calculate_open_risk_fraction(normalized, equity=float(account.equity), calc_profit=calc)
        baseline = self.store.observe(account_key=account_fingerprint(account.server, account.login),
                                      equity=float(account.equity), now=now)
        return {**baseline, "equity": float(account.equity), "open_risk_fraction": exposure.fraction,
                "open_positions": exposure.position_count,
                "unresolved_positions": exposure.unresolved_positions,
                "missing_stop_positions": exposure.missing_stop_positions,
                "calculation_failed_positions": exposure.calculation_failed_positions,
                "daily_start_equity": baseline["daily_start_equity"]}
