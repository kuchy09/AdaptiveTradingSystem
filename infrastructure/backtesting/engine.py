"""A deliberately small, leakage-aware one-bar signal simulator."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from infrastructure.analysis.ohlc import prepare_ohlc


@dataclass(frozen=True)
class BacktestResult:
    trades: pd.DataFrame
    equity_curve: pd.DataFrame
    metrics: dict


def run_next_bar_backtest(candles: pd.DataFrame, signals, *, initial_cash: float = 10_000.0,
                          units: float = 1.0, spread: float = 0.0, slippage: float = 0.0,
                          commission_per_unit: float = 0.0) -> BacktestResult:
    """Signal at close[i], enter open[i+1], exit open[i+2]; no overlapping positions."""
    frame = prepare_ohlc(candles)
    signal_values = list(signals)
    if len(signal_values) != len(frame) or any(value not in (-1, 0, 1) for value in signal_values):
        raise ValueError("signals must align to candles and contain only -1, 0, or 1")
    if initial_cash <= 0 or units <= 0 or min(spread, slippage, commission_per_unit) < 0:
        raise ValueError("cash/units must be positive and costs non-negative")
    rows = []
    cost_per_unit = spread + 2 * slippage + 2 * commission_per_unit
    for index in range(max(0, len(frame) - 2)):
        side = signal_values[index]
        if side == 0:
            continue
        entry_idx, exit_idx = index + 1, index + 2
        entry = float(frame.open.iloc[entry_idx])
        exit_price = float(frame.open.iloc[exit_idx])
        gross = (exit_price - entry) * side * units
        cost = cost_per_unit * units
        rows.append({
            "signal_time": frame.time.iloc[index], "entry_time": frame.time.iloc[entry_idx],
            "exit_time": frame.time.iloc[exit_idx], "side": "LONG" if side > 0 else "SHORT",
            "entry": entry, "exit": exit_price, "gross_pnl": gross, "cost": cost,
            "net_pnl": gross - cost,
        })
    trades = pd.DataFrame(rows, columns=["signal_time", "entry_time", "exit_time", "side", "entry", "exit", "gross_pnl", "cost", "net_pnl"])
    pnl = trades.net_pnl if not trades.empty else pd.Series(dtype=float)
    equity = initial_cash + pnl.cumsum()
    curve = pd.DataFrame({"equity": [initial_cash, *equity.tolist()]})
    peak = curve.equity.cummax()
    drawdown = ((peak - curve.equity) / peak).max() if len(curve) else 0.0
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_loss = abs(float(losses.sum()))
    metrics = {
        "trade_count": int(len(trades)),
        "net_pnl": float(pnl.sum()) if len(pnl) else 0.0,
        "return_fraction": float((curve.equity.iloc[-1] - initial_cash) / initial_cash),
        "win_rate": float(len(wins) / len(pnl)) if len(pnl) else 0.0,
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss else None,
        "max_drawdown_fraction": float(drawdown),
    }
    return BacktestResult(trades, curve, metrics)
