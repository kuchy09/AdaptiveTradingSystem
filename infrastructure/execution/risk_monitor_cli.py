"""Continuously sample demo-account equity and stop-defined open exposure."""

from __future__ import annotations

import argparse
import json
import math
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

from infrastructure.execution.portfolio_risk import MT5PortfolioRiskSource, RiskStateStore
from infrastructure.mt5_connector import MT5Connector


def _emit_error(exc):
    print(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
        "orders_sent": False,
    }, separators=(",", ":")), flush=True)


def _run_worker(args):
    connector = MT5Connector(terminal_path=args.terminal_path, timeout=args.mt5_timeout_ms)

    def emit(snapshot):
        alerts = []
        equity = float(snapshot["equity"])
        peak = float(snapshot["peak_equity"])
        daily_start = float(snapshot["daily_start_equity"])
        drawdown = max(0.0, (peak - equity) / peak) if peak > 0 and snapshot["trusted"] else None
        daily_loss = max(0.0, (daily_start - equity) / daily_start) if daily_start > 0 and snapshot["trusted"] else None
        open_risk = float(snapshot["open_risk_fraction"])
        if not snapshot["trusted"]:
            alerts.append("baseline_untrusted")
        if snapshot["unresolved_positions"]:
            alerts.append("position_risk_unresolved")
            if snapshot.get("missing_stop_positions", 0):
                alerts.append("positions_missing_stop_loss")
            if snapshot.get("calculation_failed_positions", 0):
                alerts.append("position_risk_calculation_failed")
        if drawdown is not None and drawdown >= args.max_drawdown_fraction:
            alerts.append("drawdown_limit")
        if daily_loss is not None and daily_loss >= args.max_daily_loss_fraction:
            alerts.append("daily_loss_limit")
        if not snapshot["unresolved_positions"] and open_risk >= args.max_open_risk_fraction:
            alerts.append("open_risk_limit")
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "ALERT" if alerts else "OK",
            "baseline": "trusted" if snapshot["trusted"] else "untrusted",
            "equity": round(equity, 2),
            "drawdown_fraction": round(drawdown, 6) if drawdown is not None else None,
            "daily_loss_fraction": round(daily_loss, 6) if daily_loss is not None else None,
            "open_risk_status": "unavailable" if snapshot["unresolved_positions"] else "calculated",
            "open_risk_fraction": None if snapshot["unresolved_positions"] else round(open_risk, 6),
            "open_risk_fail_closed": bool(snapshot["unresolved_positions"]),
            "positions": int(snapshot["open_positions"]),
            "unresolved_positions": int(snapshot["unresolved_positions"]),
            "missing_stop_positions": int(snapshot.get("missing_stop_positions", 0)),
            "calculation_failed_positions": int(snapshot.get("calculation_failed_positions", 0)),
            "reason": snapshot["reason"],
            "alerts": alerts,
            "orders_sent": False,
        }
        print(json.dumps(record, separators=(",", ":")), flush=True)
        return not alerts

    try:
        connector.connect()
        account = connector.get_account_status()
        if account["trade_mode"] != 0:
            raise RuntimeError("Risk monitor is restricted to an MT5 demo account")
        source = MT5PortfolioRiskSource(
            connector, RiskStateStore(args.store, timezone_name=args.timezone,
                                      max_sample_gap_seconds=args.interval_seconds * 2 + 5))
        print("Monitoring demo portfolio risk; JSON lines follow. No orders are sent.", flush=True)
        while True:
            try:
                if connector.get_account_status()["trade_mode"] != 0:
                    raise RuntimeError("Risk monitor is restricted to an MT5 demo account")
                healthy = emit(source.snapshot(now=datetime.now(timezone.utc)))
            except Exception as exc:
                _emit_error(exc)
                if args.once:
                    return 1
                connector.disconnect()
                time.sleep(args.interval_seconds)
                try:
                    connector.connect()
                    if connector.get_account_status()["trade_mode"] != 0:
                        raise RuntimeError("Risk monitor is restricted to an MT5 demo account")
                except Exception as reconnect_exc:
                    _emit_error(reconnect_exc)
            if args.once:
                return 0 if healthy else 2
            time.sleep(args.interval_seconds)
    except KeyboardInterrupt:
        print("Risk monitoring stopped.", flush=True)
        return 0
    except Exception as exc:
        _emit_error(exc)
        return 1
    finally:
        connector.disconnect()


def _run_supervisor(args):
    command = [sys.executable, "-m", "infrastructure.execution.risk_monitor_cli", "--_worker",
               "--terminal-path", args.terminal_path, "--store", args.store,
               "--interval-seconds", str(args.interval_seconds), "--timezone", args.timezone,
               "--mt5-timeout-ms", str(args.mt5_timeout_ms),
               "--max-drawdown-fraction", str(args.max_drawdown_fraction),
               "--max-daily-loss-fraction", str(args.max_daily_loss_fraction),
               "--max-open-risk-fraction", str(args.max_open_risk_fraction)]
    if args.once:
        command.append("--once")
    worker = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1)
    messages: queue.Queue[str | None] = queue.Queue()

    def read_output():
        try:
            for line in worker.stdout:
                messages.put(line.rstrip("\r\n"))
        finally:
            messages.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    deadline = time.monotonic() + args.startup_timeout_seconds
    got_snapshot = False
    try:
        while True:
            wait = None if got_snapshot else max(0.0, deadline - time.monotonic())
            try:
                line = messages.get(timeout=wait)
            except queue.Empty:
                worker.terminate()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                _emit_error(TimeoutError(
                    f"MT5 risk snapshot did not arrive within {args.startup_timeout_seconds}s; "
                    "check terminal IPC/session"
                ))
                return 1
            if line is None:
                return worker.wait()
            if line:
                print(line, flush=True)
                try:
                    record = json.loads(line)
                    got_snapshot = got_snapshot or record.get("status") in {"OK", "ALERT"}
                except json.JSONDecodeError:
                    pass
    except KeyboardInterrupt:
        worker.terminate()
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
        print("Risk monitoring stopped.", flush=True)
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-path", required=True)
    parser.add_argument("--store", default="data/execution/risk_state.sqlite3")
    parser.add_argument("--interval-seconds", type=int, default=30)
    parser.add_argument("--timezone", default="Africa/Nairobi")
    parser.add_argument("--mt5-timeout-ms", type=int, default=15_000)
    parser.add_argument("--once", action="store_true", help="Take one read-only risk snapshot and exit")
    parser.add_argument("--max-drawdown-fraction", type=float, default=0.10)
    parser.add_argument("--max-daily-loss-fraction", type=float, default=0.03)
    parser.add_argument("--max-open-risk-fraction", type=float, default=0.03)
    parser.add_argument("--startup-timeout-seconds", type=int, default=25)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.mt5_timeout_ms < 1:
        parser.error("--mt5-timeout-ms must be positive")
    if not 5 <= args.interval_seconds <= 60:
        parser.error("--interval-seconds must be between 5 and 60 for trusted sampling")
    if not 5 <= args.startup_timeout_seconds <= 60:
        parser.error("--startup-timeout-seconds must be between 5 and 60")
    for name in ("max_drawdown_fraction", "max_daily_loss_fraction", "max_open_risk_fraction"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1]")

    return _run_worker(args) if args._worker else _run_supervisor(args)


if __name__ == "__main__":
    raise SystemExit(main())
