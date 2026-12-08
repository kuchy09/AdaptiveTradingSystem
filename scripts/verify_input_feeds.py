"""Read-only preflight for the agent pipeline's live input feeds."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone

from infrastructure.feeds.news_social import (
    FeedError,
    GDELTNewsSource,
    RSSNewsSource,
    XRecentSearchSource,
)
from infrastructure.feeds.economic_calendar import OfficialEconomicCalendarSource
from infrastructure.feeds.economic_data import BLSPublicDataSource


TIMEFRAMES = ("M5", "M15", "M30", "H1", "H4")
NEWS_MAX_AGE_SECONDS = 6 * 60 * 60


def _utc(value):
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _provider_status(name, source, *, probe, instrument):
    optional = name in {"GDELT", "X"}
    configured = True if name == "GDELT" else bool(source.configured) if name == "RSS" else bool(source.bearer_token)
    result = {"configured": configured, "optional": optional,
              "probed": bool(probe and configured)}
    if not configured:
        result["status"] = "unconfigured"
        return result
    if not probe:
        result["status"] = "configured_unverified"
        return result
    try:
        rows = source.fetch(instrument)
        parsed = []
        for row in rows:
            raw = row.get("published_at")
            if not raw:
                continue
            try:
                parsed.append(_utc(datetime.fromisoformat(str(raw).replace("Z", "+00:00"))))
            except ValueError:
                continue
        fresh_count = sum(
            0 <= (datetime.now(timezone.utc) - item).total_seconds() <= NEWS_MAX_AGE_SECONDS
            for item in parsed
        )
        if fresh_count:
            status = "connected_with_source_warnings" if getattr(source, "last_errors", []) else "connected"
        elif rows:
            status = "connected_but_stale"
        else:
            status = "connected_no_matching_records"
        result.update({
            "status": status,
            "record_count": len(rows),
            "latest_published_at_utc": max(parsed).isoformat() if parsed else None,
            "fresh_record_count": fresh_count,
        })
        if getattr(source, "last_errors", []):
            result["source_warnings"] = source.last_errors
    except FeedError as exc:
        # FeedError is deliberately provider-safe and never includes credentials.
        result.update({"status": "error", "error": str(exc)})
    except Exception as exc:  # Report an adapter failure without dumping payloads.
        result.update({"status": "error", "error": type(exc).__name__})
    return result


def _mt5_status(*, terminal_path, symbol, timeout_ms):
    from infrastructure.mt5_connector import MT5Connector

    connector = MT5Connector(terminal_path=terminal_path, timeout=timeout_ms)
    result = {"probed": True, "connected": False, "symbol": symbol, "timeframes": {}}
    try:
        connector.connect()
        result["connected"] = True
        result["terminal"] = connector.get_terminal_status()
        result["symbol_info"] = connector.select_symbol(symbol)
        now = datetime.now(timezone.utc)
        tick = connector.get_tick(symbol)
        tick_age = (now - _utc(tick["time"])).total_seconds()
        result["tick"] = {
            "available": True,
            "timestamp_utc": _utc(tick["time"]).isoformat(),
            "age_seconds": round(tick_age, 2),
            "fresh_for_pipeline": 0 <= tick_age <= 30,
            "bid": tick["bid"],
            "ask": tick["ask"],
        }
        intervals = {"M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240}
        for timeframe in TIMEFRAMES:
            candles = connector.get_candles(symbol, timeframe=timeframe, count=1, start_pos=1)
            stamp = _utc(candles.iloc[-1]["time"].to_pydatetime())
            age = (now - stamp).total_seconds()
            result["timeframes"][timeframe] = {
                "completed_candle_available": True,
                "latest_completed_candle_utc": stamp.isoformat(),
                "age_seconds": round(age, 2),
                "within_pipeline_age_limit": 0 <= age <= intervals[timeframe] * 60 * 3,
            }
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        connector.disconnect()
    return result


def _bounded_mt5_probe(*, terminal_path, symbol, timeout_ms):
    """Run native MT5 IPC in a child so a blocked DLL cannot hang preflight."""
    command = [sys.executable, "-m", "scripts.verify_input_feeds", "--_mt5-worker",
               "--symbol", symbol, "--terminal-path", terminal_path,
               "--mt5-timeout-ms", str(timeout_ms)]
    wall_timeout = max(12.0, timeout_ms / 1000 + 4.0)
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=wall_timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"probed": True, "connected": False,
                "error": f"MT5 probe exceeded {wall_timeout:g}s wall-clock limit; check terminal IPC/session."}
    try:
        result = json.loads(completed.stdout)
    except (json.JSONDecodeError, TypeError):
        return {"probed": True, "connected": False,
                "error": "MT5 probe returned no valid status; native MT5 IPC may have terminated the worker."}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--probe-mt5", action="store_true", help="Connect to MT5 and read tick/completed bars only")
    parser.add_argument("--probe-remote", action="store_true", help="Make one read-only request to each configured news/social API")
    parser.add_argument("--probe-calendars", action="store_true", help="Read official Fed, BLS, and BEA release calendars")
    parser.add_argument("--probe-economic-data", action="store_true", help="Read recent BLS actuals from its free public API")
    parser.add_argument("--terminal-path", default=r"C:\Program Files\MetaTrader 5\terminal64.exe")
    parser.add_argument("--mt5-timeout-ms", type=int, default=8_000)
    parser.add_argument("--_mt5-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.mt5_timeout_ms < 1:
        parser.error("--mt5-timeout-ms must be positive")

    if args._mt5_worker:
        print(json.dumps(_mt5_status(terminal_path=args.terminal_path, symbol=args.symbol,
                                    timeout_ms=args.mt5_timeout_ms), default=str))
        return 0

    rss = RSSNewsSource()
    gdelt = GDELTNewsSource()
    x_source = XRecentSearchSource()
    calendar_data = OfficialEconomicCalendarSource().fetch() if args.probe_calendars or args.probe_remote else None
    economic_data = (
        BLSPublicDataSource().fetch(
            refresh=args.probe_economic_data,
            allow_network=args.probe_remote or args.probe_economic_data,
        )
        if args.probe_economic_data or args.probe_remote else None
    )
    report = {
        "read_only": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": args.symbol,
        "feeds": {
            "RSS_news": _provider_status("RSS", rss, probe=args.probe_remote, instrument=args.symbol),
            "GDELT_news": _provider_status("GDELT", gdelt, probe=args.probe_remote, instrument=args.symbol),
            "X_social": _provider_status("X", x_source, probe=args.probe_remote, instrument=args.symbol),
        },
        "economic_calendars": (
            {"probed": True, **calendar_data}
            if calendar_data is not None
            else {"probed": False, "status": "configured_unverified",
                  "providers": {name: {"status": "configured_unverified", "url": url}
                                for name, url in OfficialEconomicCalendarSource.sources.items()}}
        ),
        "economic_data": economic_data if economic_data is not None else {"status": "configured_unverified",
                                                                            "endpoint": BLSPublicDataSource.endpoint},
        "mt5": _bounded_mt5_probe(terminal_path=args.terminal_path, symbol=args.symbol,
                                  timeout_ms=args.mt5_timeout_ms) if args.probe_mt5 else {"probed": False},
        "predictive_model": {
            "status": "not_checked",
            "note": "This preflight does not activate or promote a model; pipeline model configuration remains separate.",
        },
    }
    feeds = report["feeds"]
    if args.probe_remote:
        news_ok = any(
            feeds[name]["status"] in {"connected", "connected_with_source_warnings"}
            for name in ("RSS_news", "GDELT_news")
        )
    else:
        news_ok = None
    calendar_ok = None
    if calendar_data is not None:
        calendar_ok = all(item.get("status") == "connected" for item in calendar_data["providers"].values())
    economic_data_ok = None
    if economic_data is not None:
        economic_data_ok = economic_data.get("status") in {"connected", "connected_uncached", "cached"}
    mt5_ok = None
    if args.probe_mt5:
        mt5 = report["mt5"]
        mt5_ok = bool(mt5.get("connected") and mt5.get("tick", {}).get("fresh_for_pipeline")
                      and all(item.get("within_pipeline_age_limit") for item in mt5.get("timeframes", {}).values())
                      and len(mt5.get("timeframes", {})) == len(TIMEFRAMES))
    report["news_feed_ready"] = news_ok
    report["social_feed_ready"] = (
        feeds["X_social"]["status"] in {"connected", "connected_no_matching_records"}
        if args.probe_remote and feeds["X_social"]["configured"] else None
    )
    report["market_feed_ready"] = mt5_ok
    report["economic_calendar_ready"] = calendar_ok
    report["economic_data_ready"] = economic_data_ok
    if news_ok is False or mt5_ok is False:
        report["input_feeds_ready"] = False
    elif calendar_ok is False:
        report["input_feeds_ready"] = False
    elif economic_data_ok is False:
        report["input_feeds_ready"] = False
    elif (news_ok is True and mt5_ok is True and calendar_ok is True
          and economic_data_ok in {None, True}):
        report["input_feeds_ready"] = True
    else:
        report["input_feeds_ready"] = None
    print(json.dumps(report, indent=2, default=str))
    return 1 if report["input_feeds_ready"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
