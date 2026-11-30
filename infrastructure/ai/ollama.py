"""Bounded Ollama text explanation; the deterministic decision stays authoritative."""

from __future__ import annotations

import json
from urllib.error import URLError
from urllib.request import Request, urlopen


class OllamaUnavailable(RuntimeError):
    pass


class OllamaExplainer:
    def __init__(self, model: str = "qwen3:4b", endpoint: str = "http://127.0.0.1:11434/api/generate", timeout: float = 15.0):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.model, self.endpoint, self.timeout = model, endpoint, timeout

    def explain(self, decision: dict, reports: list[dict]) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "prompt": (
                "Explain this already-computed trading-system decision in two concise sentences. "
                "Do not change the action, invent market facts, recommend execution, or override risk.\n"
                + json.dumps({"decision": decision, "reports": reports}, ensure_ascii=False)
            ),
        }
        request = Request(self.endpoint, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (OSError, URLError, json.JSONDecodeError) as exc:
            raise OllamaUnavailable(f"Ollama explanation request failed: {exc}") from exc
        text = body.get("response")
        if not isinstance(text, str) or not text.strip():
            raise OllamaUnavailable("Ollama returned no explanation text")
        return text.strip()
