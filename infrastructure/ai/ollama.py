"""Bounded Ollama text explanation; the deterministic decision stays authoritative."""

from __future__ import annotations

import json
from urllib.error import URLError
from urllib.request import Request, urlopen


class OllamaUnavailable(RuntimeError):
    def __init__(self, message: str, *, stage: str, endpoint: str):
        super().__init__(message)
        self.stage = stage
        self.endpoint = endpoint


class OllamaExplainer:
    def __init__(
        self,
        model: str = "qwen3-trading:latest",
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        timeout: float = 60.0,
    ):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.model, self.endpoint, self.timeout = model, endpoint, timeout
        self.base_url = endpoint.removesuffix("/api/generate").rstrip("/")

    def _request_json(self, endpoint: str, *, payload: dict | None = None, stage: str) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (OSError, URLError, json.JSONDecodeError) as exc:
            raise OllamaUnavailable(
                f"Ollama {stage} request failed: {exc}", stage=stage, endpoint=endpoint
            ) from exc
        if not isinstance(body, dict):
            raise OllamaUnavailable(
                f"Ollama {stage} response was not a JSON object", stage=stage, endpoint=endpoint
            )
        return body

    def health(self) -> dict:
        version_endpoint = f"{self.base_url}/api/version"
        tags_endpoint = f"{self.base_url}/api/tags"
        version = self._request_json(version_endpoint, stage="health")
        tags = self._request_json(tags_endpoint, stage="models")
        models = tags.get("models", [])
        requested_name = self.model.split(":", 1)[0]
        installed = next(
            (item for item in models if item.get("name", "").split(":", 1)[0] == requested_name),
            None,
        )
        if installed is None:
            raise OllamaUnavailable(
                f"Configured Ollama model '{self.model}' is not installed",
                stage="models",
                endpoint=tags_endpoint,
            )
        details = installed.get("details", {})
        return {
            "ok": True,
            "version": version.get("version"),
            "model": installed.get("name"),
            "family": details.get("family"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
        }

    def explain(self, decision: dict, reports: list[dict]) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"num_predict": 128},
            "prompt": (
                "Explain this already-computed trading-system decision in two concise sentences. "
                "Do not change the action, invent market facts, recommend execution, or override risk.\n"
                + json.dumps({"decision": decision, "reports": reports}, ensure_ascii=False)
            ),
        }
        body = self._request_json(self.endpoint, payload=payload, stage="inference")
        text = body.get("response")
        if not isinstance(text, str) or not text.strip():
            raise OllamaUnavailable(
                "Ollama returned no explanation text", stage="inference", endpoint=self.endpoint
            )
        return text.strip()
