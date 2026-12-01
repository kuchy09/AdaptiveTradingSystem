# Adaptive AI Trading System — Master Roadmap

This is the project’s implementation plan and status record. Work proceeds phase by phase; each phase produces a usable component with tests before downstream components depend on it.

## System boundaries

- Market-data access remains read-only during Phases 1–6.
- The language model may interpret structured analysis, but it cannot authorize or place orders.
- Risk checks can veto any proposed decision. `NO_TRADE` is a normal decision.
- Phase 7 builds an execution gateway only after the preceding research, backtest, and paper-trading gates are met. Any live or demo execution requires explicit configuration and separate operator authorization.
- Historical data, credentials, model weights, logs, and generated outputs do not belong in Git.

## Phase status

| Phase | Status | Current checkpoint |
|---|---|---|
| 1. Desktop and AI infrastructure | Complete | Python 3.11.9, Ollama 0.40.19, and Qwen3 4B Instruct 2507 Q4_K_M are verified. The Python health/inference check passed on 2026-12-01. The GGUF stays in Downloads and is ignored by Git; setup checks its size and SHA-256 before building the configured Ollama model. Hardware details are in `HARDWARE_INVENTORY.md`. |
| 2. Market data infrastructure | In progress | Collection, Parquet/SQLite/DuckDB storage, quality summaries, session-aware gap classification, and repeat verification are implemented. The user's Africa/Nairobi weekly calendar is in `config/market_sessions_xauusd.json`. A live repeat run added zero rows on its second pass for all five timeframes. The report still flags open-session missing slots: M5 113, M15 77, M30 78, H1 73, H4 0; these require review against terminal history before the collected dataset is accepted. |
| 3. Market intelligence | Complete | `market-intel-v1` definitions cover trailing EMA/RSI/ATR/realized volatility, explicit warm-up labels, confirmed three-bar swings, support/resistance evidence, and deterministic trend/volatility regimes. The reproducible historical report passed OHLC/time validation and prefix-stability checks on all five saved XAUUSD timeframes. Data-gap counts are retained for review; the report does not claim predictive accuracy or profitability. |
| 4. Multi-agent development | Complete; live feed adapters in progress | Technical, market-intelligence, News/Social Intelligence, predictive, risk, strategy-selection, and M5 Scalping agents independently emit schema-versioned reports. `core.live_pipeline` now gathers completed MT5 bars/account/tick context and builds all agent reports and per-timeframe executive decisions. FMP news and X recent-search adapters are implemented, but API credentials/access are not configured or verified. |
| 5. Central decision engine | Complete | Validated JSON report boundary, instrument/timeframe-scoped consensus, duplicate-vote rejection, confidence/margin thresholds, mandatory matching risk report, explicit `NO_TRADE`, and report-bundle CLI are implemented. Qwen explanation output is schema-checked and cannot change the action. Local Qwen 0.40.19 / qwen3-trading:latest explanation verification passed on 2026-12-01. |
| 6. Predictive intelligence | Complete | Reproducible XGBoost/HMM research pipeline, purged expanding walk-forward evaluation, fold-local feature selection, training-only probability calibration, prevalence baseline, versioned artifacts/registry, and latest-candle predictive reports are implemented and run on all five saved XAUUSD timeframes. The M15 XGBoost candidate met the numerical gate; the M5, M30, H1, and H4 candidates did not. No candidate has been promoted. |
| 7. Trading execution | Implemented; gated and disabled | `TradingRuntime` connects validated agent reports to central decisions and paper recording. Persistent portfolio-risk state now tracks a verified equity peak and daily baseline, while the MT5 risk source calculates open-position stop risk in account currency; missing stops, stale sampling, missed midnight coverage, or unseeded history veto. A demo-only seed command requires broker-record values and typed confirmation, and a monitor command keeps the baseline current. The demo-only gateway still requires explicit enablement/operator approval, emergency-stop clearance, demo-account verification, and an explicit stop/target plan. FMP/X credentials are absent and the MT5 connection attempt did not return, so live feed credentials/account mode remain unverified. Gateway remains disabled; Phase 2 and Phase 8 gates remain open; no order was sent. |
| 8. Backtesting and paper trading | In progress | Next-bar, one-bar simulation includes spread, slippage, and commissions; JSONL paper ledger is present. Multi-position portfolio behavior and regime-stratified forward validation remain. |
| 9. Continuous learning | In progress | Rolling prediction outcome monitor and explicit model promotion gate are present. Automated retraining, drift policy, and rollback workflows remain unimplemented. |

## Phase 1 — Desktop and AI infrastructure

1. Record CPU, memory, GPU, operating system, and available storage.
2. Verify Python 3.11 and the project virtual environment.
3. Verify Ollama service health and installed model artifacts.
4. Build the configured Qwen model from `Modelfile` when its referenced GGUF file is present.
5. Add a small Python-to-Ollama health/inference check with bounded timeouts and structured errors.
6. Track source in Git; ignore environments, credentials, data, model artifacts, logs, and caches.

**Exit criteria:** reproducible local environment instructions, successful model health/inference check, and a clean initial source tree with no private or generated data tracked.

## Phase 2 — Market data infrastructure

1. Keep the existing MT5 connector read-only.
2. Collect completed XAUUSD candles for M5, M15, M30, H1, and H4.
3. Validate required fields, positive finite prices, OHLC relationships, timestamps, and duplicate timestamps. Preserve UTC.
4. Store candles as deduplicated Parquet and support historical reads.
5. Classify gaps using the provided weekly session schedule: count slots inside open sessions separately from slots in the weekend closure, and label mixed gaps without hiding missing open-session bars. Never synthesize absent candles.
6. SQLite collection metadata/checkpoints and DuckDB historical queries are implemented; DuckDB runtime loading and the native query test passed on this Windows installation on 2026-12-01.
7. Use the JSON data-quality summary and `--verify-repeat` option as part of the reproducible historical collection procedure.

**Exit criteria:** repeatable collection with no duplicate records, documented gap handling, tests using fake MT5 data, a successful read-only collection from the user's terminal, and a reusable data-quality summary.

## Phase 3 — Market intelligence

1. Implemented `market-intel-v1` trailing EMA(12/26), RSI(14), ATR(14), and 20-bar realized volatility with explicit warm-up behavior; the 20-bar realized-volatility window is distinct from the 30-bar regime statistics window.
2. Implemented unique three-left/three-right swing confirmation and latest support/resistance snapshots; reports expose only confirmed levels with pivot/confirmation times, age, and ATR-normalized distance.
3. Implemented deterministic range/trend/transition rules using normalized EMA spread and trailing ATR/close statistics.
4. Implemented LOW/NORMAL/HIGH volatility labels, volatility-transition detection, and detailed versioned agent reports with signal rationale, invalidation, indicators, and nominal-interval gap counts.
5. Added `agents.market_cli` for stored Parquet data and reproducible historical reports with data checks and a prefix-invariance audit for features, regimes, and confirmed swings. On 2026-12-01, all five saved XAUUSD timeframes passed OHLC/timestamp validation and prefix checks.

**Exit criteria:** met for the descriptive intelligence component. Historical evaluation validates causality and coverage, not predictive performance or profitability.

## Phase 4 — Multi-agent development

Implemented technical, news/social, market-intelligence, predictive, risk, strategy-selection, and scalping agents as independent modules. Each emits the versioned `AgentReport` contract with UTC timestamp, instrument, timeframe, signal, confidence, evidence, and invalidation conditions. `LiveAgentPipeline` gathers completed MT5 candles and account/quote snapshots and runs all seven roles per selected timeframe, including the M5 Scalping Agent. FMP news and X recent-search adapters normalize attributable, timestamped records; live use requires credentials and provider access in local configuration. The predictive report remains unavailable/non-directional unless an active registry model is supplied. The M5 agent detects completed-bar pullback/reclaim setups and fails closed outside M5, during transitions/high volatility, on conflicts, or without risk freshness evidence. Agents recommend only; only central decisions can be routed to the separate demo gateway.

**Exit criteria:** met for independent execution on recorded inputs, schema-valid reports, attributable news/social sources and timestamps, and tests for missing/stale/untrusted inputs, risk vetoes, strategy conflicts, regime/volatility no-trade cases, and M5 scalping setup filters. Live feed acquisition is a separate provider integration.

## Phase 5 — Central decision engine

Implemented `DecisionEngine`, `DecisionOrchestrator`, and `core.decision_cli` for serialized agent reports. Inputs are schema-validated, scoped to one instrument/timeframe, and limited to one vote per known agent. The default consensus requires at least two distinct fresh directional agents at confidence ≥0.55 and a 5% weighted vote margin. A single fresh, non-directional, passing risk report is mandatory; ties, duplicate votes, malformed reports, insufficient support, stale risk, and vetoes produce `NO_TRADE`. Decisions carry the selected timeframe.

The optional Qwen explanation is requested only after the deterministic decision is fixed. The response must be valid JSON, echo the exact action, and include a bounded explanation; a mismatch or service failure cannot modify the action. The local Ollama/Qwen health and inference check passed on 2026-12-01. The CLI only emits a decision; it has no trading gateway.

**Exit criteria:** met for deterministic decisions, malformed/stale input handling, conflict and duplicate-vote cases, mandatory risk veto, explicit no-trade behavior, report-bundle execution, and validated local-model explanations.

## Phase 6 — Predictive intelligence

Implemented `predictive-features-v1` trailing returns, volatility, indicator, candle, and volume features with a three-candle future-direction target. Expanding walk-forward folds purge the label horizon; feature ranking is fit only on each fold’s training segment, then XGBoost probabilities are calibrated on a later training-only holdout. Out-of-sample metrics are compared with a prevalence baseline. A Gaussian HMM is trained as an unsupervised regime candidate. Dataset fingerprints, features, time ranges, model settings, fold metrics, acceptance criteria, and artifact paths are recorded in the ignored local model registry. `agents.predictive_cli` emits the latest-candle report from a saved XGBoost model.

Acceptance criteria are fixed before promotion: at least 250 out-of-sample rows, balanced accuracy of at least 0.50, and Brier score better than the prevalence baseline. Candidates that fail remain unpromoted; no automatic promotion is allowed. On 2026-12-01 the experiments ran on all five saved XAUUSD timeframes. M15 met the numeric thresholds (441 out-of-sample rows, 0.521 balanced accuracy, 0.2584 Brier versus 0.2590 prevalence baseline); M5, M30, H1, and H4 did not. The M15 candidate remains unpromoted pending independent/forward review and explicit operator approval. The HMM remains exploratory and ineligible for predictive promotion.

**Exit criteria:** reproducible training/evaluation, baseline comparisons, candidate registry records, latest-candle report generation, and documented promotion criteria are implemented. This completes the research-pipeline component, not evidence that a profitable or promotion-ready model exists.

## Phase 7 — Trading execution

An isolated MT5 demo-only gateway and paper-first `TradingRuntime` are implemented. The gateway requires deliberate configuration, explicit operator approval, a cleared emergency-stop setting, current portfolio risk context, and a confirmed MT5 demo account. The default state is disabled, and there is no live mode. Agent reports and Qwen explanations cannot call MT5 directly; only the deterministic executive decision can be routed. Before any execution trial, review Phase 2's open-session data gaps and Phase 8's cost-inclusive backtest/forward-paper gates, then add position/order reconciliation and demonstrate the emergency shutdown. No broker order was sent during implementation or verification.

**Exit criteria:** gateway safety tests, demo-only configuration, explicit operator enablement, and emergency shutdown demonstrated before any execution trial.

## Phase 8 — Backtesting and paper trading

Backtest each strategy independently with spread, commissions, slippage, market closures, and realistic order/stop behavior. Report performance by regime and run forward paper trading. Compare each prediction to its subsequently observed outcome.

**Exit criteria:** reproducible runs, no look-ahead, cost-inclusive results, forward evaluation, and predeclared acceptance thresholds. A profitable historical result alone is insufficient.

## Phase 9 — Continuous learning

Track agent/model quality, detect degradation, retrain only from validated datasets, compare candidates to deployed versions, and promote only through documented tests and approval gates. Preserve rollback capability and full model/data lineage.

**Exit criteria:** monitored evaluation, reproducible candidate comparisons, controlled promotion/rollback, and audit history.

## Immediate next work

1. Review the quality report using `config/market_sessions_xauusd.json`; investigate missing candle slots that fall inside the supplied open sessions, including mixed weekend/open gaps.
2. Review central decisions on recorded report bundles; keep MT5 order execution disabled.
3. Review Phase 6 candidate reports before any promotion decision; collect more representative data and reassess the target/features if predictive candidates are needed.

## Current test checkpoint

The offline suite currently reports **63 passed, 0 skipped**. Phase 3 agent report and causality checks, Phase 4 agent contracts, risk snapshot/limit vetoes, strategy-selection context and conflict cases, M5 scalping confirmation/spread/volatility filters, central-engine consensus and Qwen explanation constraints, news/social attribution, freshness and untrusted-input handling, DuckDB, and data-repeatability checks pass. These tests use synthetic candles and do not validate live broker data or strategy profitability.
