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
| 1. Desktop and AI infrastructure | In progress | Python 3.11.9 and Ollama 0.40.19 client are present. `Modelfile` exists. Ollama endpoint was not running at last inspection; model availability and Python-to-Ollama communication remain to verify. Git initialization is pending filesystem permission for the protected `.git` directory. Hardware inventory remains incomplete because Windows system inventory APIs were unavailable in this environment. |
| 2. Market data infrastructure | In progress | Read-only MT5 connector and historical candle collector are present. UTC/OHLC validation, Parquet upsert storage, SQLite collection metadata, and DuckDB Parquet query support are implemented. Offline tests cover these components. The DuckDB DLL is blocked by the current Windows application-control policy, so its query test is skipped; the collector has not yet been run against the live terminal. |
| 3. Market intelligence | Not started | Technical indicators, market structure, deterministic regime and volatility-transition analysis, and historical evaluation remain. |
| 4. Multi-agent development | Not started | Technical, news, market-intelligence, predictive, risk, and strategy-selection agents remain. Define shared report contracts before adding agents. |
| 5. Central decision engine | Not started | Qwen orchestration, agent communication, structured decisions, conflict handling, and explicit no-trade behavior remain. |
| 6. Predictive intelligence | Not started | XGBoost, HMM regime modeling, feature selection, leakage-safe walk-forward validation, and a model registry remain. |
| 7. Trading execution | Not started; gated | Execution gateway, sizing, stop validation, reconciliation, and emergency shutdown remain disabled until research and simulation gates pass. |
| 8. Backtesting and paper trading | Not started | Independent strategy backtests, costs and slippage, regime evaluation, forward paper trading, and prediction outcome tracking remain. |
| 9. Continuous learning | Not started | Agent evaluation, degradation monitoring, validated retraining, model comparisons, and gated model promotion remain. |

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
5. Distinguish normal market closures from missing observations before declaring timestamp gaps faulty.
6. SQLite collection metadata/checkpoints and DuckDB historical queries are implemented; verify DuckDB runtime loading in the target Windows environment.
7. Add data-quality summaries and a reproducible historical collection procedure.

**Exit criteria:** repeatable collection with no duplicate records, documented gap handling, tests using fake MT5 data, and a successful read-only collection from the user's terminal.

## Phase 3 — Market intelligence

1. Implement deterministic indicators with explicit warm-up and missing-value behavior.
2. Analyze swing structure, support/resistance candidates, and trend context.
3. Classify trend, range, and transition regimes using documented rules.
4. Detect volatility levels and transitions.
5. Evaluate classifications on historical data without look-ahead leakage.

**Exit criteria:** versioned feature definitions, reproducible historical reports, and tests covering boundary and warm-up cases.

## Phase 4 — Multi-agent development

Implement technical, news, market-intelligence, predictive, risk, and strategy-selection agents as independent modules. Every report uses a versioned schema containing timestamp, instrument, timeframe, analysis, signal, confidence, evidence, and invalidation conditions. Missing or stale input must be explicit.

**Exit criteria:** each agent can run independently on recorded inputs and emit schema-valid reports; news sources and timestamps are attributable.

## Phase 5 — Central decision engine

Connect Qwen as a constrained orchestrator over validated reports. Produce schema-validated decisions, resolve disagreements with documented rules, enforce a risk veto, and make no-trade an explicit output. The LLM cannot call MT5 trading functions.

**Exit criteria:** deterministic decision policy tests, malformed/stale input handling, conflict cases, risk-veto cases, and no-trade cases.

## Phase 6 — Predictive intelligence

Train XGBoost and HMM models on time-ordered data. Prevent leakage in features and labels, perform feature selection only within training folds, use walk-forward validation, calibrate probabilities, and register dataset/feature/training/validation metadata for every model version.

**Exit criteria:** reproducible training and evaluation, baseline comparisons, model registry entries, and promotion criteria defined before model promotion.

## Phase 7 — Trading execution

Only after Phases 2–6 and Phase 8's required simulation gates are reviewed, implement an isolated MT5 execution gateway with position sizing, stop-loss validation, order reconciliation, idempotency, audit logs, and a tested emergency shutdown. Default state is disabled. Intelligence and Qwen never receive unrestricted order-placement access.

**Exit criteria:** gateway safety tests, demo-only configuration, explicit operator enablement, and emergency shutdown demonstrated before any execution trial.

## Phase 8 — Backtesting and paper trading

Backtest each strategy independently with spread, commissions, slippage, market closures, and realistic order/stop behavior. Report performance by regime and run forward paper trading. Compare each prediction to its subsequently observed outcome.

**Exit criteria:** reproducible runs, no look-ahead, cost-inclusive results, forward evaluation, and predeclared acceptance thresholds. A profitable historical result alone is insufficient.

## Phase 9 — Continuous learning

Track agent/model quality, detect degradation, retrain only from validated datasets, compare candidates to deployed versions, and promote only through documented tests and approval gates. Preserve rollback capability and full model/data lineage.

**Exit criteria:** monitored evaluation, reproducible candidate comparisons, controlled promotion/rollback, and audit history.

## Immediate next work

1. Complete Phase 1's hardware and Ollama/model verification.
2. Finish Phase 2 storage/query and metadata components, then perform a read-only collection run against MT5.
3. Begin Phase 3 with deterministic indicators and historical validation; do not jump to predictive or execution work before the data foundation is verified.
