"""JSON metadata registry; model promotion requires passed evaluation and approval."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path


VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ModelRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _load(self):
        if not self.path.exists():
            return {"schema_version": 1, "models": []}
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if value.get("schema_version") != 1 or not isinstance(value.get("models"), list):
            raise ValueError("Unsupported or malformed model registry")
        return value

    def _save(self, value):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
            temporary.replace(self.path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def register_candidate(self, *, version: str, model_type: str, dataset_fingerprint: str,
                           features: list[str], training_period: tuple[str, str],
                           validation_metrics: dict, validation_passed: bool, artifact_path: str | None = None,
                           training_metadata: dict | None = None):
        if not VERSION_RE.fullmatch(version) or not model_type or not dataset_fingerprint:
            raise ValueError("version, model_type and dataset_fingerprint are required")
        if not features or len(set(features)) != len(features):
            raise ValueError("features must be non-empty and unique")
        registry = self._load()
        record = {
            "version": version, "model_type": model_type,
            "dataset_fingerprint": dataset_fingerprint, "features": features,
            "training_period": list(training_period), "validation_metrics": validation_metrics,
            "training_metadata": training_metadata or {},
            "validation_passed": bool(validation_passed), "artifact_path": artifact_path,
            "status": "candidate", "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        existing = next((item for item in registry["models"] if item["version"] == version), None)
        if existing is not None:
            if existing["status"] != "candidate":
                raise ValueError(f"Cannot replace non-candidate model version: {version}")
            record["created_utc"] = existing["created_utc"]
            record["updated_utc"] = datetime.now(timezone.utc).isoformat()
            registry["models"][registry["models"].index(existing)] = record
            self._save(registry)
            return record
        registry["models"].append(record)
        self._save(registry)
        return record

    def promote(self, version: str, *, approved: bool = False):
        if approved is not True:
            raise PermissionError("Explicit operator approval is required for model promotion")
        registry = self._load()
        candidate = next((item for item in registry["models"] if item["version"] == version), None)
        if candidate is None:
            raise KeyError(version)
        if candidate["status"] != "candidate" or not candidate["validation_passed"]:
            raise ValueError("Only a validation-passing candidate can be promoted")
        for item in registry["models"]:
            if item["status"] == "active":
                item["status"] = "retired"
        candidate["status"] = "active"
        candidate["promoted_utc"] = datetime.now(timezone.utc).isoformat()
        self._save(registry)
        return candidate

    def list_models(self):
        return list(self._load()["models"])
