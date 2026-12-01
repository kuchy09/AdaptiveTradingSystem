"""Check the configured local Ollama service, model, and Python inference path."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from infrastructure.ai.ollama import OllamaExplainer, OllamaUnavailable


def main() -> int:
    explainer = OllamaExplainer()
    try:
        health = explainer.health()
        explanation = explainer.explain(
            {"action": "NO_TRADE", "rationale": "Local connectivity check; no market data."},
            [],
        )
    except OllamaUnavailable as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": {
                        "type": type(exc).__name__,
                        "stage": exc.stage,
                        "endpoint": exc.endpoint,
                        "message": str(exc),
                    },
                },
                indent=2,
            )
        )
        return 1

    print(
        json.dumps(
            {"ok": True, "health": health, "inference": {"ok": True, "response": explanation}},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
