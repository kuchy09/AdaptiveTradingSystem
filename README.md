# Adaptive AI Trading System

The nine-phase implementation plan, current completion status, safety boundaries, and exit criteria live in [ROADMAP.md](ROADMAP.md). This project is being built incrementally; the status table reflects components present in the repository rather than planned features.

## Current implementation

- Phases 1–2: Python 3.11.9, verified Ollama service/model connectivity, read-only MT5 connector, historical collector, validation, Parquet storage, SQLite metadata, and DuckDB query code. A live MT5 collection has not been verified; DuckDB's native DLL is blocked by Windows application control.
- Phases 3–5: deterministic trailing indicators/regimes, confirmed market structure, standardized agent reports, first-pass agents, risk veto, deterministic `NO_TRADE` decision engine, and optional Qwen explanations.
- Phases 6, 8, and 9: leakage-aware walk-forward helpers, optional XGBoost/HMM training adapters, model registry with manual promotion gate, simple cost-aware backtest, paper ledger, and prediction degradation monitor.
- Phase 7: fail-closed sizing/stop checks only. No order-placement functionality exists or is enabled.

The research components are early-stage building blocks. Tests use synthetic data; they do not establish live data quality, predictive performance, or profitability. See [ROADMAP.md](ROADMAP.md) for remaining user/environment actions.

## Local Qwen model

The project uses Qwen3 4B Instruct 2507, Q4_K_M, through the existing Ollama `Modelfile`. Keep the GGUF in your Downloads folder; the setup script verifies its checksum and places it in the ignored `models/` folder when needed. Git tracks the setup and checksum, not the 2.50 GB binary. Run the setup script from the repository root:

```powershell
.\scripts\setup_qwen_model.ps1
ollama run qwen3-trading
```

The setup script accepts the exact model from either your Downloads folder or the project's `models/` folder, checks the expected byte size and SHA-256, then builds the unchanged `qwen3-trading` Ollama model from `Modelfile`. If Ollama is not running yet, start it and rerun the script. To verify only the local file without building the Ollama model, run `.\scripts\setup_qwen_model.ps1 -SkipOllamaCreate`.

Verify the local service, installed model, and Python inference path with:

```powershell
.\.venv\Scripts\python.exe .\scripts\verify_ollama.py
```

The required GGUF is 2,497,280,736 bytes (about 2.33 GiB), SHA-256 `2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e`. Keep that file in Downloads when cloning the project on another machine. The detailed hardware snapshot and prior inference check are in [HARDWARE_INVENTORY.md](HARDWARE_INVENTORY.md).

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

Optional Phase 6 model dependencies are listed separately in `requirements-modeling.txt`; the project does not download model weights or train models during installation.
