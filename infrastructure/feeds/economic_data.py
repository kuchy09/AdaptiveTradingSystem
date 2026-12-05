"""Cached, keyless official U.S. macroeconomic actuals from the BLS API."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EconomicDataError(RuntimeError):
    pass


class BLSPublicDataSource:
    """Fetch published BLS observations; this source does not provide consensus."""

    endpoint = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
    cache_ttl = timedelta(hours=24)
    max_response_bytes = 2_000_000
    series = {
        "CPI_U_all_items_SA": {
            "series_id": "CUSR0000SA0", "unit": "index",
            "label": "CPI-U all items, seasonally adjusted",
        },
        "CPI_U_core_SA": {
            "series_id": "CUSR0000SA0L1E", "unit": "index",
            "label": "CPI-U all items less food and energy, seasonally adjusted",
        },
        "total_nonfarm_employment": {
            "series_id": "CES0000000001", "unit": "thousands of jobs",
            "label": "Total nonfarm payroll employment",
        },
        "unemployment_rate": {
            "series_id": "LNS14000000", "unit": "percent",
            "label": "Unemployment rate",
        },
    }

    def __init__(self, *, cache_path=None, timeout=12):
        self.cache_path = Path(cache_path) if cache_path else (
            Path(__file__).resolve().parents[2] / "data" / "feeds" / "bls_macro_latest.json"
        )
        self.timeout = timeout

    @staticmethod
    def _age(retrieved_at, now):
        try:
            stamp = datetime.fromisoformat(str(retrieved_at).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                return None
            return now.astimezone(timezone.utc) - stamp.astimezone(timezone.utc)
        except (TypeError, ValueError):
            return None

    def _read_cache(self):
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data.get("schema_version") == 1 and isinstance(data.get("observations"), list):
                return data
        except (OSError, ValueError, AttributeError):
            pass
        return None

    def _request(self, *, now):
        current_year = now.astimezone(timezone.utc).year
        payload = {
            "seriesid": [item["series_id"] for item in self.series.values()],
            "startyear": str(current_year - 2),
            "endyear": str(current_year),
        }
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "AdaptiveTradingSystem/1.0 (public BLS data client)",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            raise EconomicDataError(f"BLS request failed: HTTP {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise EconomicDataError(f"BLS request failed: {type(exc).__name__}") from exc
        if len(raw) > self.max_response_bytes:
            raise EconomicDataError("BLS response exceeded the size limit")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EconomicDataError("BLS returned invalid JSON") from exc
        if not isinstance(body, dict) or body.get("status") != "REQUEST_SUCCEEDED":
            raise EconomicDataError("BLS did not return a successful data response")
        result_data = body.get("Results")
        if not isinstance(result_data, dict) or not isinstance(result_data.get("series"), list):
            raise EconomicDataError("BLS response has no valid series data")
        results = result_data["series"]
        by_id = {item.get("seriesID"): item.get("data", []) for item in results if isinstance(item, dict)}
        observations = []
        retrieved = now.astimezone(timezone.utc).isoformat()
        for key, config in self.series.items():
            entries = by_id.get(config["series_id"], [])
            valid = []
            for entry in entries:
                if not isinstance(entry, dict) or not str(entry.get("period", "")).startswith("M"):
                    continue
                try:
                    year = int(entry["year"])
                    month = int(str(entry["period"])[1:])
                    value = float(entry["value"])
                    if not 1 <= month <= 12 or not math.isfinite(value):
                        continue
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                valid.append((year, month, entry, value))
            if not valid:
                continue
            year, month, entry, value = max(valid, key=lambda row: (row[0], row[1]))
            observations.append({
                "provider": "BLS",
                "indicator": key,
                "label": config["label"],
                "series_id": config["series_id"],
                "value": value,
                "unit": config["unit"],
                "year": year,
                "period": entry.get("period"),
                "reference_period": f"{entry.get('periodName', month)} {year}",
                "footnotes": [note.get("text", "") for note in entry.get("footnotes", []) if isinstance(note, dict) and note.get("text")],
                "retrieved_at_utc": retrieved,
                "consensus": None,
                "actual_source": self.endpoint,
            })
        if len(observations) != len(self.series):
            raise EconomicDataError("BLS response omitted one or more configured series")
        return {"schema_version": 1, "retrieved_at_utc": retrieved, "observations": observations}

    def fetch(self, *, now=None, refresh=False, allow_network=False):
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        cache = self._read_cache()
        age = self._age(cache.get("retrieved_at_utc"), now) if cache else None
        if not refresh and age is not None and timedelta(0) <= age < self.cache_ttl:
            return {"status": "cached", "cache_age_seconds": round(age.total_seconds()),
                    "endpoint": self.endpoint, **cache}
        if not refresh and not allow_network:
            if cache is not None:
                return {"status": "stale_cache", "error": "cache is older than 24 hours",
                        "cache_age_seconds": round(age.total_seconds()) if age is not None else None,
                        "endpoint": self.endpoint, **cache}
            return {"status": "unavailable", "error": "no cached BLS observations; refresh with the read-only preflight",
                    "endpoint": self.endpoint, "retrieved_at_utc": None, "observations": []}
        try:
            payload = self._request(now=now)
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                status = "connected"
            except OSError:
                status = "connected_uncached"
            return {"status": status, "cache_age_seconds": 0,
                    "endpoint": self.endpoint, **payload}
        except EconomicDataError as exc:
            if cache is not None:
                return {"status": "stale_cache", "error": str(exc),
                        "cache_age_seconds": round(age.total_seconds()) if age is not None else None,
                        "endpoint": self.endpoint, **cache}
            return {"status": "error", "error": str(exc), "endpoint": self.endpoint,
                    "retrieved_at_utc": None, "observations": []}
