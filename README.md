# Adaptive AI Trading System

The nine-phase implementation plan, current completion status, safety boundaries, and exit criteria live in [ROADMAP.md](ROADMAP.md). This project is being built incrementally; the status table reflects components present in the repository rather than planned features.

## Current implementation

- Phases 1–2: Python 3.11.9, verified Ollama service/model connectivity, read-only MT5 collector, validated Parquet storage, SQLite metadata, DuckDB query code, reusable quality summaries, and optional broker-session-aware gap handling. On 2026-12-01, a live repeat check passed for M5, M15, M30, H1, and H4; each second collection added zero rows. The latest stored datasets have zero duplicate timestamps. Broker-specific classification still needs the XAUUSD session schedule.
- Phases 3–5: deterministic market intelligence, independent versioned agents including news/social and M5 scalping, risk veto, deterministic `NO_TRADE` decision engine, and optional Qwen explanations.
- Phase 6: reproducible XGBoost/HMM research pipeline with purged walk-forward validation, training-fold feature selection, probability calibration, prevalence baseline comparison, versioned artifacts, and approval-gated registry. The saved XAUUSD candidates currently fail the promotion gate and remain unpromoted. Phases 8–9 include a cost-aware backtest, paper ledger, and prediction degradation monitor.
- Phase 7: fail-closed sizing/stop checks only. No order-placement functionality exists or is enabled.

The research components are early-stage building blocks. Tests use synthetic data; they do not establish live data quality, predictive performance, or profitability. See [ROADMAP.md](ROADMAP.md) for remaining user/environment actions.

## Phase 3 — Market intelligence

`MarketIntelligenceAgent` emits deterministic trend and volatility regimes, current indicators, confirmed support/resistance levels, and data-gap context. Feature definitions are tagged `market-intel-v1`: EMA(12/26), RSI(14), ATR(14), 20-bar realized volatility, normalized EMA spread for trend strength, and ATR/close volatility bands. The realized-volatility window is separate from the 30-bar regime statistics window. Regimes use a ±0.8 trend-strength threshold; volatility transition is ATR/close above 1.5 times the preceding 30-bar median. Warm-up rows remain `UNKNOWN`; unavailable inputs produce a neutral report. Swing evidence includes pivot and confirmation times, age, and ATR-normalized distance. The agent report is descriptive context, not an entry instruction.

Run the agent on stored Parquet candles for the selected instrument and timeframes:

```powershell
.\.venv\Scripts\python.exe -m agents.market_cli --symbol XAUUSD --timeframes M5 M15 M30 H1 H4 --output data\analysis\market_agent_reports.json
```

Create a reproducible historical summary from stored candles and run a prefix-stability check for future-data leakage:

```powershell
.\.venv\Scripts\python.exe -m infrastructure.analysis.historical_evaluation --output data\analysis\market_intelligence_report.json
```

The report checks OHLC/time validity, warm-up coverage, regime and volatility counts, confirmed swing levels, interval gaps, and whether trailing features/regimes and already-confirmed swings stay unchanged when later rows are appended. This is a causality and data-coverage check; it does not claim predictive accuracy or profitability.

## Phase 4 — Multi-agent development and News/Social Intelligence

Each agent returns the shared schema-versioned `AgentReport`; reports include UTC time, instrument, timeframe, signal, confidence, evidence, and invalidation conditions. Missing, stale, or unsupported inputs produce explicit neutral reports or counts. The News and Social Intelligence Agent aggregates public RSS headlines and GDELT DOC results; X posts remain an optional credentialed social input.

Input records must provide `source_type` (`news` or `social`), `source` (publisher/platform), a timezone-aware `published_at`, and a `headline` or `text`. Optional `instrument`/`instruments`, `id`, and `url` fields support relevance and attribution. The agent uses the bounded English lexicon `market-text-en-v1`, ignores stale, future, duplicate, malformed, or explicitly unrelated records, and reports source/time coverage. Social-only confidence is capped below the decision engine's directional threshold. Raw article/post text is not copied into reports.

Analyze a JSON array of recorded items with:

```powershell
.\.venv\Scripts\python.exe -m agents.news_cli --input data\feeds\xauusd.json --instrument XAUUSD --timeframe H1
```

This deterministic text-sentiment report is descriptive. It does not establish news credibility, predictive accuracy, or profitability.

### Risk Intelligence Agent

`RiskAgent.review` requires a current equity/peak-equity snapshot plus spread and ATR. Its defaults veto drawdown at 10% and spread above 20% of ATR. Optional checks cover daily loss (3% default), planned per-trade risk (1% default, hard-capped at 2%), combined open plus proposed risk (3% default), free margin/margin level (300% minimum default), and whether the proposed stop is protective for the side. Missing optional snapshots are explicitly marked as not assessed during a general account review. If a proposed trade is supplied, daily-start equity, planned and open risk, margin, side, entry, protective stop, and timezone-aware account/market snapshot times (30-second freshness by default) must be complete; incomplete trade context fails closed. Malformed supplied snapshots also fail closed. Stale/future or cross-instrument input reports and upstream vetoes also block.

Example from the application layer (values must come from a current, trusted account/market snapshot):

```python
from agents.risk import RiskAgent

risk_report = RiskAgent().review(
    reports, instrument="XAUUSD", timeframe="H1",
    equity=account_equity, peak_equity=peak_equity, spread=current_spread, atr=current_atr,
    daily_start_equity=daily_start_equity, planned_risk_fraction=0.005,
    open_risk_fraction=0.01, free_margin=free_margin, margin_level=margin_level,
    proposed_side="LONG", entry=entry_price, stop=stop_price,
    account_snapshot_time=account_snapshot_time, market_snapshot_time=market_snapshot_time,
)
```

The report is a veto/context signal and never places an order. The decision engine requires a fresh, non-directional risk report matching the requested instrument; MT5 execution remains disabled.

### Strategy Selection Agent

`StrategySelectionAgent` consumes the `MarketIntelligenceAgent` report and checks that instrument, timeframe, and timestamps match. It selects trend-following LONG/SHORT only when the market regime, technical report, and fresh non-veto risk report agree. A fresh directional predictive report can add confirmation; a strong opposing prediction returns FLAT. HIGH/UNKNOWN volatility, volatility transitions, stale or mismatched reports, and missing risk or technical confirmation all return FLAT. RANGE selects only `mean_reversion_research_only` with a FLAT signal; it does not claim a range-entry rule. The agent recommends a strategy candidate and never creates an order.

### Scalping Agent

`ScalpingAgent` detects short-horizon M1 and M5 candidates from completed candles. Its default mode uses trend pullback/reclaim rules. The bounded demo multi-position mode also allows a range-momentum candidate aligned to the Technical Agent. Both modes require fresh reports, a passing risk report, a current spread/ATR limit, and complete indicator warm-up.

Pass only completed M1 or M5 bars (for MT5, the closed-bar history request) and matching-timeframe reports to `ScalpingAgent.analyze(...)`. It emits a strategy candidate report with the short-horizon evidence and invalidation conditions. This rule has not been shown profitable, and it does not set order size, place trades, or replace the central risk gate.

```python
from agents.strategy import StrategySelectionAgent

strategy_report = StrategySelectionAgent().select(
    market_report=market_report, technical_report=technical_report,
    predictive_report=predictive_report, risk_report=risk_report,
)
```

## Phase 5 — Central Executive Engine

The central decision engine accepts validated `AgentReport` objects and returns a versioned `Decision` with action, instrument, timeframe, rationale, confidence, and contributing agents. Its default policy requires one fresh, non-directional, passing risk report; at least two distinct directional agents with confidence ≥0.55; and a weighted vote margin of at least 5%. Duplicate agent votes, ambiguous risk reports, invalid reports, ties, insufficient support, and risk vetoes return `NO_TRADE`. Votes are scoped to one instrument and timeframe. The report bundle can be a JSON array or an object with a `reports` array; each report uses the shared schema.

Run the deterministic engine on a saved JSON report bundle:

```powershell
.\.venv\Scripts\python.exe -m core.decision_cli --input data\analysis\decision_reports.json --instrument XAUUSD --timeframe H1
```

Add `--explain` to request a concise explanation from the local Qwen model. Qwen must return JSON containing the exact already-computed action and a bounded explanation; invalid output or service failure leaves the deterministic decision untouched. The command only emits a decision report. It has no MT5 order-placement path.

## Phase 6 — Predictive Machine Learning Intelligence

Install the optional model packages in the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-modeling.txt
```

Train/evaluate XGBoost directional candidates and an unsupervised Gaussian HMM on stored candles:

```powershell
.\.venv\Scripts\python.exe -m infrastructure.modeling.train_cli --symbol XAUUSD --timeframes M5 M15 M30 H1 H4
```

The target is the direction of the close three candles ahead. Features use trailing observations only. Expanding walk-forward folds purge the target horizon; feature selection occurs inside each training fold, and Platt calibration uses a later holdout from that training fold. Reports compare calibrated probabilities to the training-prevalence baseline and record the dataset fingerprint, feature version, time ranges, metrics, acceptance criteria, and artifact paths. Artifacts, reports, and the model registry are written under the Git-ignored `data/models/phase6/` directory.

To emit a latest-candle `AgentReport` from a saved XGBoost candidate, use its matching metadata sidecar:

```powershell
.\.venv\Scripts\python.exe -m agents.predictive_cli --model data\models\phase6\<model>.json --metadata data\models\phase6\<model>.json.metadata.json --symbol XAUUSD --timeframe H1 --allow-candidate-research
```

The predictive CLI returns `FLAT` unless the model version is active in the registry. Add `--allow-candidate-research` only to inspect an unpromoted research candidate. The validation gate requires at least 250 out-of-sample rows, balanced accuracy of at least 0.50, and a Brier score better than the prevalence baseline. No model is automatically promoted. In the 2026-12-01 saved-candle run, the M15 candidate met the numerical gate; M5, M30, H1, and H4 did not. M15 remains an unpromoted candidate pending independent/forward review and explicit operator approval. The HMM is registered as an exploratory regime model and cannot pass the predictive promotion gate on likelihood alone. Historical validation is not evidence of future performance or profitability.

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

### Live agent inputs and demo-first evaluation

`core.live_pipeline.LiveAgentPipeline` fetches live account/tick snapshots and completed MT5 bars for M1, M5, M15, M30, H1, and H4, then runs the Technical, Market Intelligence, News/Social, Predictive, Risk, Strategy Selection, and M1/M5 Scalping agents. It returns reports and executive decisions per timeframe; it does not place orders. Stale ticks/candles and missing portfolio-risk context fail closed. `RiskStateStore` persists the equity high-water and daily-start baseline in ignored local SQLite; `MT5PortfolioRiskSource` derives current open-position risk from broker positions and stop losses using MT5's account-currency profit calculator. Positions without a stop or with uncalculable risk count as unresolved and veto trading.

The first risk-state observation is deliberately untrusted. Seed the baseline only from verified broker records by running `python -m infrastructure.execution.risk_state_cli --terminal-path "C:\Program Files\MetaTrader 5\terminal64.exe" --peak-equity <verified-peak> --daily-start-equity <verified-day-start> --source-note "broker statement ..."`. The tool checks the connected account is demo and asks for typed confirmation; it sends no orders. Stored baselines are bound to a hashed account identifier. For a single monitor health snapshot, run `python -m infrastructure.execution.risk_monitor_cli --terminal-path "C:\Program Files\MetaTrader 5\terminal64.exe" --once`. It prints one JSON status line and exits nonzero if risk is alerted or untrusted. The first unseeded snapshot is expected to report `baseline_untrusted`; do not replace verified historical peak/day-start values with guesses. If a position's stop risk is unresolved, `open_risk_fraction` is reported as `null` and `open_risk_status` as `unavailable`; this avoids presenting the internal fail-closed veto sentinel as a measured percentage. The output distinguishes positions missing a stop from positions whose MT5 risk calculation failed. After verified seeding, keep the same command running without `--once` to sample equity/open risk every 30 seconds. It emits alert JSON lines and retries MT5 after snapshot failures. A monitor gap over the configured limit or missed local-midnight coverage invalidates the baseline and vetoes trades. The local day uses Africa/Nairobi. `LiveAgentPipeline` uses this portfolio risk source by default; pass `risk_source=` only to inject a controlled monitor or test double.

`RSSNewsSource` reads public feed URLs and relevance terms from `config/news_rss_feeds.json`; the configured feeds include BBC/CNBC plus official Federal Reserve monetary-policy, BLS, and BEA releases. It uses only feed headlines, short descriptions, publication timestamps, publisher labels, and article links; it does not scrape article pages. `GDELTNewsSource` queries the no-key GDELT DOC API for recent gold and macroeconomic coverage. It serializes requests across local processes, applies a 30-second cooldown after provider/network errors, and keeps a six-hour local last-good cache; cached evidence still passes the agents' normal timestamp-freshness checks. The live pipeline combines available RSS and GDELT results, removes duplicate links, and continues with whichever source responds if another is temporarily unavailable. RSS selection is keyword-bounded and can miss stories that do not use configured terms. `OfficialEconomicCalendarSource` reads the BLS iCalendar, BEA machine-readable release-date JSON, and Federal Reserve FOMC schedule. `BLSPublicDataSource` exposes recent official CPI, core CPI, nonfarm payroll, and unemployment actuals through the no-registration BLS v1 API; it caches results for 24 hours and the live pipeline reads the cache without making background network requests. These series report published actuals and reference periods, not release-time values or market consensus. The calendar and actuals sources do not calculate surprise or scenario probabilities. X remains an optional plug-in, included only when `X_BEARER_TOKEN` is configured in the local ignored `.env`. The legacy FMP adapter remains available for accounts with endpoint access, but it is not the default; this free account's FMP news endpoint returned HTTP 402.

Check feed configuration without connecting to MT5 or making provider requests:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_input_feeds
```

To also verify the read-only MT5 quote and completed candles for all pipeline timeframes:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_input_feeds --probe-mt5 --terminal-path "C:\Program Files\MetaTrader 5\terminal64.exe"
```

Add `--probe-remote` to make read-only requests to the configured RSS URLs, GDELT, and the official Fed/BLS/BEA calendars; it checks X only when its token is configured. It also uses the cached BLS observations or fetches them if the cache is missing/expired. `--probe-calendars` checks only the official release calendars. Use `--probe-economic-data` to force one fresh BLS API request (the public API is free and does not require registration). The report omits credentials, headlines, and social post text. These public RSS, calendar, GDELT, and BLS v1 actuals require no paid subscription or API key. The news freshness check matches the agent's six-hour evidence window. No preflight option submits orders. Review response statuses, source warnings, timestamps, and counts; a successful empty response means the source answered but returned no matching current headlines.

The demo runner evaluates the Scalping Agent on M1 and M5, and the active XGBoost Predictive Agent on M15. The validation-passing M15 model is stored in the local, Git-ignored model registry and artifact directory. Orders use a 1.5 ATR stop and 2R target; per-order risk is capped at 2%. When Pepperstone's minimum lot exceeds the requested risk fraction, the runner adjusts the order budget to the minimum-lot risk, capped at 2%.

Use `--scalping-only --once` for one M1/M5 analysis cycle. The optional `--multi-position-scalping` demo mode supports up to 6–8 XAUUSD positions, checks managed positions every five seconds, and closes a position when fresh estimated net P/L exceeds the configured threshold (default 0, with no extra profit buffer). It stages at most one entry per completed-candle signal and permits a replacement after a profitable close, so one signal cannot fan out into six nearly identical orders at once. By default it is bounded to ten minutes, a maximum of two position batches, and a 10% aggregate risk budget; use `--max-runtime-seconds`, `--max-demo-orders`, `--max-open-positions`, `--max-entries-per-signal`, `--entry-cooldown-seconds`, and `--max-total-risk-fraction` to change those bounds. It only manages positions carrying the system's magic number and remains restricted to a verified MT5 demo account. Live-account execution is not implemented.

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

Print a JSON data-quality summary (UTC coverage, duplicate count, and gap classifications) with `--quality-report`. For XAUUSD, the command loads `config/market_sessions_xauusd.json` by default. That calendar records the user-provided Africa/Nairobi schedule: open Monday 00:00 through Friday-Saturday midnight, closed from Friday-Saturday midnight through Sunday-Monday midnight. Each gap includes `missing_intervals`: contiguous spans with `from_utc` / `to_utc_exclusive` and their Africa/Nairobi equivalents, plus `session_status` (`scheduled_open` or `scheduled_closed`). The end is exclusive. Override the default with `--sessions-file` for another symbol or schedule. Schedule status is a calendar comparison; it does not establish that every scheduled candle should exist. Holidays and outages are not modeled. No absent candles are synthesized.

To compare scheduled-open gaps with the terminal's available tick history, run `scripts\\run_mt5_gap_tick_audit.cmd` while MT5 is running and connected. This audit reads ticks only and sends no orders. `tick_result` means `ticks_returned`, `zero_ticks_returned`, or `unavailable`; it describes MT5's response and does not change the supplied schedule or declare a market closure. Adjacent-candle controls show whether the terminal returned ticks immediately around the first open gap.

An optional external backfill agent can plan or request scheduled-open gaps from Twelve Data. First run a no-request plan with `python -m scripts.backfill_gaps --timeframes M5`. To make API calls, add `TWELVEDATA_API_KEY` to the ignored local `.env` file and explicitly pass `--fetch`; API requests may consume provider credits. External bars are written under ignored `data/external/backfill/`, compared against overlapping MT5 OHLC bars, and never merged into the primary MT5 store automatically. The external commodity feed may differ from the broker's XAUUSD feed, and its volume is not treated as MT5 tick or real volume.

To stage a TradingView backfill, export chart data to CSV from the exact provider ticker and timeframe, then run `python -m scripts.prepare_tradingview_backfill --csv <file> --source-ticker <provider:ticker> --timeframe <M5|M15|M30|H1|H4>`. Set the TradingView chart to UTC before exporting if its CSV timestamps have no timezone, and pass `--naive-timezone UTC`. The importer selects only timestamps currently missing inside scheduled-open intervals, checks overlapping OHLC values, and writes a provenance-tagged candidate under ignored `data/external/tradingview_backfill/`. It never edits or merges the MT5 Parquet store; review feed identity and the report before using any candidate.

To verify repeatability against the live terminal, use `--verify-repeat` (optionally with `--quality-report`). It collects each selected timeframe twice and succeeds only when the second upsert adds zero rows, the stored count stays constant, and the stored dataset remains unchanged. The command only reads market data and writes local Parquet/SQLite files.

The MT5 initialization timeout defaults to 60,000 milliseconds. Change it with `--mt5-timeout`, for example `--mt5-timeout 120000` for two minutes. A longer timeout only waits longer; it will not fix an IPC pipe that never responds.

Files are stored under `data/historical/symbol=<symbol>/timeframe=<timeframe>/candles.parquet`. Repeated collection merges by UTC candle-open time; a revised candle replaces the old record. Run tests without opening an MT5 session:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The MT5 terminal must be running and logged in for live collection. If needed, pass `--terminal-path` with the terminal executable path. MT5 history availability depends on the broker terminal's downloaded history and configured chart history limits.

Optional Phase 6 packages are listed separately in `requirements-modeling.txt`; installing the base environment does not train models or download model weights.
