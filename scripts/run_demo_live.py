"""Run the M5 agent pipeline continuously against an MT5 demo account."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

from core.live_pipeline import LiveAgentPipeline
from core.trading_runtime import TradingRuntime
from infrastructure.execution.safety import DemoExecutionConfig, ExecutionGateway
from infrastructure.mt5_connector import MT5Connector, mt5


TIMEFRAME = "M5"
MAX_DEMO_RISK_FRACTION = 0.005


def _evidence_number(report, key):
    prefix = key + "="
    for item in report.evidence:
        if item.startswith(prefix):
            try:
                value = float(item[len(prefix):])
                return value if math.isfinite(value) and value > 0 else None
            except (TypeError, ValueError):
                return None
    return None


def _trade_plan(*, connector, symbol, side, atr, risk_state, risk_fraction,
                stop_atr_multiple, reward_risk):
    info = mt5.symbol_info(symbol)
    tick = connector.get_tick(symbol)
    if info is None:
        raise RuntimeError("MT5 did not provide symbol metadata")
    reference = float(tick["ask"] if side == "LONG" else tick["bid"])
    point = float(info.point)
    broker_minimum = max(point, float(getattr(info, "trade_stops_level", 0)) * point)
    stop_distance = max(float(atr) * stop_atr_multiple, broker_minimum + point)
    target_distance = stop_distance * reward_risk
    if side == "LONG":
        stop, target = reference - stop_distance, reference + target_distance
    else:
        stop, target = reference + stop_distance, reference - target_distance
    return {
        "risk_fraction": risk_fraction,
        "stop": round(stop, int(info.digits)),
        "target": round(target, int(info.digits)),
        "risk_context": {
            "peak_equity": risk_state.get("peak_equity"),
            "daily_start_equity": risk_state.get("daily_start_equity"),
            "open_risk_fraction": risk_state.get("open_risk_fraction"),
        },
    }


def _run_cycle(*, connector, pipeline, runtime, args):
    completed = connector.get_candles(args.symbol, timeframe=TIMEFRAME, count=1, start_pos=1)
    candle_time = completed.iloc[-1]["time"].to_pydatetime()
    candle_key = candle_time.isoformat()
    bundle = pipeline.run_once(
        instrument=args.symbol, timeframes=(TIMEFRAME,), candle_count=args.candle_count,
    )
    reports = bundle["reports_by_timeframe"][TIMEFRAME]
    market_report = next(report for report in reports if report.agent_id == "market_intelligence")
    decision = bundle["decisions"][TIMEFRAME]
    record = {
        "timestamp_utc": bundle["timestamp"].isoformat(),
        "completed_candle_utc": candle_key,
        "symbol": args.symbol,
        "account_mode": "demo",
        "decision": decision.action,
        "confidence": round(decision.confidence, 4),
        "risk_trusted": bool(bundle["risk_state"].get("trusted")),
        "risk_vetoed": bool(decision.risk_vetoed),
    }
    if decision.action not in {"LONG", "SHORT"}:
        record["execution"] = "NO_TRADE"
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key

    positions = mt5.positions_get(symbol=args.symbol)
    if positions is None:
        raise RuntimeError("MT5 could not read open positions")
    if positions:
        record["execution"] = "SKIPPED_EXISTING_POSITION"
        record["open_positions"] = len(positions)
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key

    if not bundle["risk_state"].get("trusted") or bundle["risk_state"].get("unresolved_positions", 0):
        record["execution"] = "BLOCKED_RISK_STATE"
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key

    atr = _evidence_number(market_report, "atr")
    if atr is None:
        record["execution"] = "BLOCKED_ATR_UNAVAILABLE"
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key

    plan = _trade_plan(
        connector=connector, symbol=args.symbol, side=decision.action, atr=atr,
        risk_state=bundle["risk_state"], risk_fraction=args.risk_fraction,
        stop_atr_multiple=args.stop_atr_multiple, reward_risk=args.reward_risk,
    )
    result = runtime.process(
        reports, instrument=args.symbol, timeframe=TIMEFRAME, mode="demo", plan=plan,
        atr=atr, idempotency_key=f"{args.symbol}:{TIMEFRAME}:{candle_key}",
        now=bundle["timestamp"],
    )
    execution = result.get("execution", {})
    record["execution"] = execution.get("status", "UNKNOWN")
    record["side"] = decision.action
    record["risk_fraction"] = args.risk_fraction
    if execution.get("status") == "ACCEPTED":
        record["order"] = execution.get("order")
        record["deal"] = execution.get("deal")
        record["volume"] = execution.get("volume")
    print(json.dumps(record, separators=(",", ":")), flush=True)
    return candle_key


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-path", required=True)
    parser.add_argument("--symbol", default="XAUUSD", choices=("XAUUSD",))
    parser.add_argument("--arm-demo", action="store_true",
                        help="Explicitly arm orders, only on a verified MT5 demo account")
    parser.add_argument("--risk-fraction", type=float, default=0.0025,
                        help="Per-order equity risk; hard capped at 0.5%%")
    parser.add_argument("--stop-atr-multiple", type=float, default=1.5)
    parser.add_argument("--reward-risk", type=float, default=2.0)
    parser.add_argument("--candle-count", type=int, default=500)
    parser.add_argument("--once", action="store_true", help="Run one M5 decision cycle and exit")
    args = parser.parse_args(argv)
    if not args.arm_demo:
        parser.error("--arm-demo is required; this runner never offers live-account execution")
    if not math.isfinite(args.risk_fraction) or not 0 < args.risk_fraction <= MAX_DEMO_RISK_FRACTION:
        parser.error(f"--risk-fraction must be in (0, {MAX_DEMO_RISK_FRACTION}] for this demo runner")
    if not math.isfinite(args.stop_atr_multiple) or args.stop_atr_multiple <= 0:
        parser.error("--stop-atr-multiple must be positive")
    if not math.isfinite(args.reward_risk) or args.reward_risk <= 0:
        parser.error("--reward-risk must be positive")
    if args.candle_count < 100:
        parser.error("--candle-count must be at least 100")

    connector = MT5Connector(terminal_path=args.terminal_path, timeout=15_000)
    gateway = ExecutionGateway(
        DemoExecutionConfig(
            enabled=True, operator_approved=True, emergency_stop=False,
            allowed_symbols=(args.symbol,), max_risk_fraction=MAX_DEMO_RISK_FRACTION,
            max_spread_to_atr=0.08,
        ),
    )
    runtime = TradingRuntime(execution_gateway=gateway)
    pipeline = LiveAgentPipeline(connector)
    last_candle = None
    try:
        connector.connect()
        account = connector.get_account_status()
        if account["trade_mode"] != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise RuntimeError("Refusing to start: the connected account is not an MT5 demo account")
        terminal = connector.get_terminal_status()
        if not terminal["trade_allowed"]:
            raise RuntimeError("Refusing to start: MT5 algorithmic trading is disabled")
        risk_state = pipeline.risk_source.snapshot()
        if not risk_state.get("trusted") or risk_state.get("unresolved_positions", 0):
            raise RuntimeError("Refusing to start: demo risk baseline or open-position risk is unresolved")
        print(json.dumps({
            "status": "LIVE_DEMO_STARTED", "symbol": args.symbol, "timeframe": TIMEFRAME,
            "risk_fraction": args.risk_fraction, "stop_atr_multiple": args.stop_atr_multiple,
            "reward_risk": args.reward_risk, "once": args.once,
            "message": "Demo account verified; only fresh M5 decisions with risk-approved protective stops can submit orders.",
        }, separators=(",", ":")), flush=True)
        while True:
            try:
                completed = connector.get_candles(args.symbol, timeframe=TIMEFRAME, count=1, start_pos=1)
                candle_time = completed.iloc[-1]["time"].to_pydatetime().isoformat()
                if candle_time != last_candle:
                    last_candle = _run_cycle(
                        connector=connector, pipeline=pipeline, runtime=runtime, args=args,
                    )
                    if args.once:
                        return 0
                else:
                    time.sleep(5)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                connector.disconnect()
                print(json.dumps({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "CYCLE_ERROR", "error": f"{type(exc).__name__}: {exc}",
                    "orders_sent": False,
                }, separators=(",", ":")), flush=True)
                if args.once:
                    return 1
                time.sleep(10)
                try:
                    connector.connect()
                    account = connector.get_account_status()
                    if account["trade_mode"] != mt5.ACCOUNT_TRADE_MODE_DEMO:
                        raise RuntimeError("Account changed; demo runner stopped")
                except Exception:
                    raise
    except KeyboardInterrupt:
        print(json.dumps({"status": "LIVE_DEMO_STOPPED"}), flush=True)
        return 0
    finally:
        connector.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
