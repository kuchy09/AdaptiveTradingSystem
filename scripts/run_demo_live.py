"""Run M1/M5 scalping and M15 predictive pipelines against an MT5 demo account."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from core.live_pipeline import LiveAgentPipeline
from core.trading_runtime import TradingRuntime
from infrastructure.execution.safety import DemoExecutionConfig, ExecutionGateway
from infrastructure.execution.safety import ExecutionDisabledError
from infrastructure.execution.position_manager import DemoProfitManager
from agents.scalping import ScalpingAgent
from infrastructure.modeling.registry import ModelRegistry
from infrastructure.mt5_connector import MT5Connector, mt5


SCALPING_TIMEFRAMES = ("M1", "M5")
TIMEFRAMES = (*SCALPING_TIMEFRAMES, "M15")
PREDICTIVE_TIMEFRAME = "M15"
MAX_DEMO_RISK_FRACTION = 0.02


def _active_predictive_model(project_root, timeframe):
    registry_path = project_root / "data" / "models" / "phase6" / "model_registry.json"
    registry = ModelRegistry(registry_path)
    active = [item for item in registry.list_models() if item.get("status") == "active"]
    matching = [item for item in active if f"_{timeframe.lower()}_" in item.get("version", "")]
    if len(matching) != 1:
        raise RuntimeError(
            f"Expected exactly one active predictive model for {timeframe}; found {len(matching)}"
        )
    record = matching[0]
    if not record.get("validation_passed"):
        raise RuntimeError("Active predictive model does not pass its registered validation gate")
    model_path = project_root / record["artifact_path"]
    metadata_path = Path(str(model_path) + ".metadata.json")
    if not model_path.is_file() or not metadata_path.is_file():
        raise RuntimeError(f"Active model artifact or metadata is missing: {record['version']}")
    return {"model_path": str(model_path), "metadata_path": str(metadata_path),
            "version": record["version"]}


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
                stop_atr_multiple, reward_risk, equity):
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
        "minimum_volume_risk_fraction": (
            stop_distance * float(info.trade_contract_size) * float(info.volume_min) / float(equity)
        ),
        "risk_context": {
            "peak_equity": risk_state.get("peak_equity"),
            "daily_start_equity": risk_state.get("daily_start_equity"),
            "open_risk_fraction": risk_state.get("open_risk_fraction"),
        },
    }


def _run_cycle(*, connector, pipeline, runtime, args, timeframe):
    completed = connector.get_candles(args.symbol, timeframe=timeframe, count=1, start_pos=1)
    candle_time = completed.iloc[-1]["time"].to_pydatetime()
    candle_key = candle_time.isoformat()
    bundle = pipeline.run_once(
        instrument=args.symbol, timeframes=(timeframe,), candle_count=args.candle_count,
    )
    reports = bundle["reports_by_timeframe"][timeframe]
    market_report = next(report for report in reports if report.agent_id == "market_intelligence")
    decision = bundle["decisions"][timeframe]
    execution_reports = reports
    if args.multi_position_scalping:
        # This trial evaluates the scalper specifically. A lone Technical or
        # Predictive vote must not accidentally become a scalping order.
        execution_reports = [report for report in reports
                             if report.agent_id in {"scalping", "risk"}]
        decision = pipeline.orchestrator.decision_engine.decide(
            execution_reports, args.symbol, now=bundle["timestamp"], timeframe=timeframe,
        )
    record = {
        "timestamp_utc": bundle["timestamp"].isoformat(),
        "completed_candle_utc": candle_key,
        "symbol": args.symbol,
        "account_mode": "demo",
        "timeframe": timeframe,
        "decision": decision.action,
        "confidence": round(decision.confidence, 4),
        "risk_trusted": bool(bundle["risk_state"].get("trusted")),
        "risk_vetoed": bool(decision.risk_vetoed),
        "rationale": decision.rationale,
        "agent_signals": {
            report.agent_id: {"signal": report.signal, "confidence": round(report.confidence, 4),
                              "summary": report.summary, "veto": report.veto,
                              "evidence": list(report.evidence)}
            for report in reports
        },
    }
    predictive = next(report for report in reports if report.agent_id == "predictive")
    record["predictive_model_version"] = next(
        (item.split("=", 1)[1] for item in predictive.evidence if item.startswith("model_version=")), None,
    )
    record["predictive_evidence"] = list(predictive.evidence)
    if decision.action not in {"LONG", "SHORT"}:
        record["execution"] = "NO_TRADE"
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key

    positions = mt5.positions_get(symbol=args.symbol)
    if positions is None:
        raise RuntimeError("MT5 could not read open positions")
    if positions and not args.multi_position_scalping:
        record["execution"] = "SKIPPED_EXISTING_POSITION"
        record["open_positions"] = len(positions)
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key
    open_slots = (max(0, args.max_open_positions - len(positions))
                  if args.multi_position_scalping else 1)
    if open_slots == 0:
        record["execution"] = "MAX_OPEN_POSITIONS_REACHED"
        record["open_positions"] = len(positions)
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key

    if args.multi_position_scalping and args.last_demo_entry_monotonic is not None:
        elapsed = time.monotonic() - args.last_demo_entry_monotonic
        if elapsed < args.entry_cooldown_seconds:
            record["execution"] = "ENTRY_COOLDOWN_ACTIVE"
            record["seconds_until_next_entry"] = round(args.entry_cooldown_seconds - elapsed, 2)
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

    if args.multi_position_scalping:
        remaining_order_slots = max(0, args.max_demo_orders - args.demo_orders_sent)
        # A single candle represents one thesis, not six independent entries.
        # Scale into later completed signals after the cooldown and risk refresh.
        batch_size = min(open_slots, remaining_order_slots, args.max_entries_per_signal)
        batch = []
        for batch_index in range(batch_size):
            live_risk = pipeline.risk_source.snapshot(now=datetime.now(timezone.utc))
            if not live_risk.get("trusted") or live_risk.get("unresolved_positions", 0):
                batch.append({"status": "BLOCKED_RISK_STATE"})
                break
            live_account = connector.get_account_status()
            plan = _trade_plan(
                connector=connector, symbol=args.symbol, side=decision.action, atr=atr,
                risk_state=live_risk, risk_fraction=args.risk_fraction,
                stop_atr_multiple=args.stop_atr_multiple, reward_risk=args.reward_risk,
                equity=live_account["equity"],
            )
            minimum_risk = plan.pop("minimum_volume_risk_fraction")
            if minimum_risk > MAX_DEMO_RISK_FRACTION:
                batch.append({"status": "BLOCKED_MINIMUM_VOLUME_EXCEEDS_DEMO_RISK_CAP",
                              "minimum_volume_risk_fraction": round(minimum_risk, 6)})
                break
            effective_risk = min(MAX_DEMO_RISK_FRACTION,
                                 max(args.risk_fraction, minimum_risk * 1.10))
            plan["risk_fraction"] = effective_risk
            try:
                result = runtime.process(
                    execution_reports, instrument=args.symbol, timeframe=timeframe, mode="demo", plan=plan,
                    atr=atr,
                    idempotency_key=(f"{args.symbol}:{timeframe}:{candle_key}:batch{batch_index}:"
                                     f"{time.time_ns()}"),
                    now=bundle["timestamp"],
                )
            except (ExecutionDisabledError, ValueError) as exc:
                batch.append({"status": "BLOCKED_EXECUTION_GATE",
                              "reason": f"{type(exc).__name__}: {exc}"})
                break
            execution = result.get("execution", {})
            if execution.get("status") != "ACCEPTED":
                batch.append({"status": execution.get("status", "UNKNOWN")})
                break
            args.demo_orders_sent += 1
            args.last_demo_entry_monotonic = time.monotonic()
            batch.append({"status": "ACCEPTED", "side": decision.action,
                          "volume": execution.get("volume"), "order": execution.get("order"),
                          "deal": execution.get("deal"), "risk_fraction": round(effective_risk, 6),
                          "stop": plan["stop"], "target": plan["target"]})
        accepted = sum(item.get("status") == "ACCEPTED" for item in batch)
        record["execution"] = "BATCH_ACCEPTED" if accepted == batch_size and batch_size else (
            "PARTIAL_BATCH" if accepted else (batch[0]["status"] if batch else "NO_CAPACITY"))
        record["open_positions_before"] = len(positions)
        record["batch_requested"] = batch_size
        record["batch_results"] = batch
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key

    plan = _trade_plan(
        connector=connector, symbol=args.symbol, side=decision.action, atr=atr,
        risk_state=bundle["risk_state"], risk_fraction=args.risk_fraction,
        stop_atr_multiple=args.stop_atr_multiple, reward_risk=args.reward_risk,
        equity=bundle["account"]["equity"],
    )
    minimum_volume_risk_fraction = plan.pop("minimum_volume_risk_fraction")
    record["minimum_volume_risk_fraction"] = round(minimum_volume_risk_fraction, 6)
    if minimum_volume_risk_fraction > MAX_DEMO_RISK_FRACTION:
        record["execution"] = "BLOCKED_MINIMUM_VOLUME_EXCEEDS_DEMO_RISK_CAP"
        record["execution_reason"] = (
            f"Broker minimum volume would risk {minimum_volume_risk_fraction:.3%}, "
            f"above the {MAX_DEMO_RISK_FRACTION:.3%} demo per-order cap."
        )
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key
    effective_risk_fraction = min(
        MAX_DEMO_RISK_FRACTION,
        max(args.risk_fraction, minimum_volume_risk_fraction * 1.10),
    )
    plan["risk_fraction"] = effective_risk_fraction
    record["risk_fraction"] = round(effective_risk_fraction, 6)
    record["risk_budget_adjusted_for_broker_minimum"] = effective_risk_fraction > args.risk_fraction
    try:
        result = runtime.process(
            execution_reports, instrument=args.symbol, timeframe=timeframe, mode="demo", plan=plan,
            atr=atr, idempotency_key=f"{args.symbol}:{timeframe}:{candle_key}",
            now=bundle["timestamp"],
        )
    except (ExecutionDisabledError, ValueError) as exc:
        record["execution"] = "BLOCKED_EXECUTION_GATE"
        record["execution_reason"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return candle_key
    execution = result.get("execution", {})
    record["execution"] = execution.get("status", "UNKNOWN")
    record["side"] = decision.action
    if execution.get("status") == "ACCEPTED":
        args.demo_orders_sent = getattr(args, "demo_orders_sent", 0) + 1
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
                        help="Per-order equity risk; hard capped at 2%% for demo testing")
    parser.add_argument("--stop-atr-multiple", type=float, default=1.5)
    parser.add_argument("--reward-risk", type=float, default=2.0)
    parser.add_argument("--candle-count", type=int, default=500)
    parser.add_argument("--once", action="store_true", help="Run one decision cycle for each enabled timeframe and exit")
    parser.add_argument("--scalping-only", action="store_true",
                        help="Run M1 and M5 scalping cycles only; skip M15 predictive trading")
    parser.add_argument("--multi-position-scalping", action="store_true",
                        help="Enable bounded M1/M5 demo scalping batches and profit exits")
    parser.add_argument("--max-open-positions", type=int, choices=(6, 7, 8), default=8,
                        help="Maximum XAUUSD positions to keep open in a demo scalping batch")
    parser.add_argument("--max-entries-per-signal", type=int, choices=(1, 2, 3, 4, 5, 6, 7, 8), default=8,
                        help="Maximum orders opened together from one completed-candle signal (default: 8)")
    parser.add_argument("--entry-cooldown-seconds", type=int, default=5,
                        help="Minimum time between new demo entries (default: 5 seconds)")
    parser.add_argument("--profit-exit-threshold", type=float, default=0.0,
                        help="Close managed positions when net floating profit exceeds this account-currency amount")
    parser.add_argument("--max-total-risk-fraction", type=float, default=None,
                        help="Aggregate demo risk budget; multi-position mode defaults to 10%%")
    parser.add_argument("--max-runtime-seconds", type=int, default=600,
                        help="Stop a continuous demo run after this many seconds (default: 600)")
    parser.add_argument("--max-demo-orders", type=int, default=None,
                        help="Stop after this many accepted demo orders (defaults to 1, or 2 position batches)")
    parser.add_argument("--poll-seconds", type=float, default=5.0,
                        help="Seconds between profit checks and candle scans (default: 5)")
    args = parser.parse_args(argv)
    if args.multi_position_scalping:
        args.scalping_only = True
        if args.max_demo_orders is None:
            args.max_demo_orders = args.max_open_positions * 2
        if args.max_total_risk_fraction is None:
            args.max_total_risk_fraction = 0.10
        if args.once:
            parser.error("--multi-position-scalping requires a bounded continuous run, not --once")
    elif args.max_total_risk_fraction is None:
        args.max_total_risk_fraction = 0.03
    if args.max_demo_orders is None:
        args.max_demo_orders = 1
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
    if not isinstance(args.max_runtime_seconds, int) or not 1 <= args.max_runtime_seconds <= 3600:
        parser.error("--max-runtime-seconds must be between 1 and 3600")
    if (not math.isfinite(args.max_total_risk_fraction)
            or not 0 < args.max_total_risk_fraction <= 0.25):
        parser.error("--max-total-risk-fraction must be in (0, 0.25]")
    if (isinstance(args.profit_exit_threshold, bool)
            or not math.isfinite(args.profit_exit_threshold) or args.profit_exit_threshold < 0):
        parser.error("--profit-exit-threshold must be finite and non-negative")
    if not isinstance(args.max_demo_orders, int) or not 1 <= args.max_demo_orders <= 32:
        parser.error("--max-demo-orders must be between 1 and 32")
    if (isinstance(args.entry_cooldown_seconds, bool)
            or not isinstance(args.entry_cooldown_seconds, int)
            or not 5 <= args.entry_cooldown_seconds <= 600):
        parser.error("--entry-cooldown-seconds must be between 5 and 600")
    if isinstance(args.poll_seconds, bool) or not math.isfinite(args.poll_seconds) or not 1 <= args.poll_seconds <= 30:
        parser.error("--poll-seconds must be between 1 and 30")

    connector = MT5Connector(terminal_path=args.terminal_path, timeout=15_000)
    gateway = ExecutionGateway(
        DemoExecutionConfig(
            enabled=True, operator_approved=True, emergency_stop=False,
            allowed_symbols=(args.symbol,), max_risk_fraction=MAX_DEMO_RISK_FRACTION,
            max_total_risk_fraction=args.max_total_risk_fraction,
            max_spread_to_atr=0.20 if args.multi_position_scalping else 0.08,
        ),
    )
    runtime = TradingRuntime(execution_gateway=gateway)
    project_root = Path(__file__).resolve().parents[1]
    predictive_model = ({} if args.scalping_only else
                        {PREDICTIVE_TIMEFRAME: _active_predictive_model(project_root, PREDICTIVE_TIMEFRAME)})
    pipeline = LiveAgentPipeline(
        connector,
        predictive_model=predictive_model,
        scalping=ScalpingAgent(
            allow_range_signals=args.multi_position_scalping,
            max_spread_to_atr=0.20 if args.multi_position_scalping else 0.08,
        ),
        risk_max_total_risk_fraction=args.max_total_risk_fraction,
        decision_min_supporting_agents=1 if args.multi_position_scalping else 2,
    )
    if args.multi_position_scalping:
        runtime.orchestrator = pipeline.orchestrator
    profit_manager = DemoProfitManager(api=mt5, magic=gateway.config.magic)
    enabled_timeframes = SCALPING_TIMEFRAMES if args.scalping_only else TIMEFRAMES
    args.demo_orders_sent = 0
    args.last_demo_entry_monotonic = None
    last_candles = {timeframe: None for timeframe in enabled_timeframes}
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
            "status": "LIVE_DEMO_STARTED", "symbol": args.symbol, "timeframes": enabled_timeframes,
            "predictive_model_version": (predictive_model.get(PREDICTIVE_TIMEFRAME) or {}).get("version"),
            "risk_fraction": args.risk_fraction, "stop_atr_multiple": args.stop_atr_multiple,
            "reward_risk": args.reward_risk, "once": args.once,
            "multi_position_scalping": args.multi_position_scalping,
            "max_open_positions": args.max_open_positions if args.multi_position_scalping else 1,
            "max_total_risk_fraction": args.max_total_risk_fraction,
            "max_runtime_seconds": args.max_runtime_seconds,
            "max_demo_orders": args.max_demo_orders,
            "max_entries_per_signal": args.max_entries_per_signal,
            "entry_cooldown_seconds": args.entry_cooldown_seconds,
            "message": "Demo account verified; M1/M5 scalping and M15 predictive decisions use completed candles and protective stops.",
        }, separators=(",", ":")), flush=True)
        if args.once:
            for timeframe in enabled_timeframes:
                _run_cycle(connector=connector, pipeline=pipeline, runtime=runtime, args=args,
                           timeframe=timeframe)
            return 0
        deadline = time.monotonic() + args.max_runtime_seconds
        while time.monotonic() < deadline:
            try:
                if args.multi_position_scalping:
                    closed = profit_manager.close_profitable_positions(
                        args.symbol, profit_threshold=args.profit_exit_threshold,
                    )
                    if closed:
                        print(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                          "profit_exits": closed}, separators=(",", ":")), flush=True)
                        if any(item.get("status") == "CLOSED" for item in closed):
                            args.last_demo_entry_monotonic = None
                        last_candles = {timeframe: None for timeframe in enabled_timeframes}
                for timeframe in enabled_timeframes:
                    completed = connector.get_candles(args.symbol, timeframe=timeframe, count=1, start_pos=1)
                    candle_time = completed.iloc[-1]["time"].to_pydatetime().isoformat()
                    if candle_time != last_candles[timeframe]:
                        last_candles[timeframe] = _run_cycle(
                            connector=connector, pipeline=pipeline, runtime=runtime, args=args,
                            timeframe=timeframe,
                        )
                if args.demo_orders_sent >= args.max_demo_orders:
                    print(json.dumps({"status": "LIVE_DEMO_TEST_STOPPED", "reason": "max_demo_orders_reached",
                                      "accepted_orders": args.demo_orders_sent}, separators=(",", ":")), flush=True)
                    return 0
                time.sleep(args.poll_seconds)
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
        print(json.dumps({"status": "LIVE_DEMO_TEST_STOPPED", "reason": "max_runtime_reached",
                          "accepted_orders": args.demo_orders_sent}, separators=(",", ":")), flush=True)
        return 0
    except KeyboardInterrupt:
        print(json.dumps({"status": "LIVE_DEMO_STOPPED"}), flush=True)
        return 0
    finally:
        connector.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
