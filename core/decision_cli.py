"""Run the central decision engine on a serialized AgentReport bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.contracts import AgentReport
from core.orchestrator import DecisionOrchestrator
from infrastructure.ai.ollama import OllamaExplainer


def _load_reports(path: Path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read report bundle: {exc}") from exc
    if isinstance(payload, dict):
        if payload.get("schema_version", 1) != 1:
            raise ValueError("Unsupported report bundle schema version")
        values = payload.get("reports")
    else:
        values = payload
    if not isinstance(values, list):
        raise ValueError("Input must be a report array or an object with a 'reports' array")
    reports = []
    for item in values:
        try:
            reports.append(AgentReport.from_dict(item))
        except (TypeError, ValueError, KeyError):
            # Preserve invalid rows so the deterministic engine fails closed with NO_TRADE.
            reports.append(item)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve agent reports into a deterministic trading decision.")
    parser.add_argument("--input", required=True, type=Path, help="JSON array or {reports: [...]} bundle")
    parser.add_argument("--instrument", required=True)
    parser.add_argument("--timeframe", help="Required decision timeframe; otherwise inferred from one risk report")
    parser.add_argument("--explain", action="store_true", help="Ask local Ollama for a bounded explanation")
    parser.add_argument("--ollama-model", default="qwen3-trading:latest")
    parser.add_argument("--ollama-endpoint", default="http://127.0.0.1:11434/api/generate")
    parser.add_argument("--ollama-timeout", type=float, default=60.0)
    args = parser.parse_args()
    try:
        reports = _load_reports(args.input)
    except ValueError as exc:
        parser.error(str(exc))

    explainer = None
    if args.explain:
        explainer = OllamaExplainer(
            model=args.ollama_model, endpoint=args.ollama_endpoint,
            timeout=args.ollama_timeout,
        )
    result = DecisionOrchestrator(explainer=explainer).evaluate(
        reports, args.instrument, timeframe=args.timeframe,
    )
    output = {
        "schema_version": 1,
        "decision": result["decision"].to_dict(),
        "explanation": result["explanation"],
        "explanation_error": result["explanation_error"],
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
