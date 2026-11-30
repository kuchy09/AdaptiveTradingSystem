# Adaptive AI Trading System

The nine-phase implementation plan, current completion status, safety boundaries, and exit criteria live in [ROADMAP.md](ROADMAP.md). This project is being built incrementally; the status table reflects components present in the repository rather than planned features.

## Current implementation

- Phase 1: Python 3.11.9 environment, Ollama `Modelfile`, and Git source tracking. Ollama service/model connectivity still needs verification.
- Phase 2: read-only MT5 connector, validated historical candle collector, Parquet storage, SQLite collection metadata, and DuckDB query support. A live collection run remains outstanding; DuckDB's native DLL is currently blocked by Windows application control.

## Historical market data collection

The historical collector uses the existing read-only MT5 connector. It requests completed candles only (`start_pos=1`) and has no order execution functionality.

Install the Parquet and test dependencies in the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

From the project root, collect the most recent 1,000 completed XAUUSD candles for each supported timeframe:

```powershell
.\.venv\Scripts\python.exe -m infrastructure.data.collect_history
```

Choose a symbol, timeframes and candle count with:

```powershell
.\.venv\Scripts\python.exe -m infrastructure.data.collect_history --symbol XAUUSD --timeframes M5 M15 H1 --count 5000
```

Files are stored under `data/historical/symbol=<symbol>/timeframe=<timeframe>/candles.parquet`. Repeated collection merges by UTC candle-open time; a revised candle replaces the old record. Run tests without opening an MT5 session:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The MT5 terminal must be running and logged in for live collection. If needed, pass `--terminal-path` with the terminal executable path. MT5 history availability depends on the broker terminal's downloaded history and configured chart history limits.
