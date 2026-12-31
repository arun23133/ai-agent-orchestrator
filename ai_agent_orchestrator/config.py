"""Validated runtime configuration (dataclass + env + JSON file)."""
from __future__ import annotations

import json
import math
import os
import pathlib
from dataclasses import dataclass, fields
from typing import Any, Mapping


@dataclass
class OrchestratorConfig:
    """Knobs for a run. Every field is validated on construction."""

    max_workers: int = 4
    default_retries: int = 0
    backoff_base_seconds: float = 0.1
    backoff_max_seconds: float = 5.0
    backoff_multiplier: float = 2.0
    jitter: bool = True
    log_level: str = "INFO"
    memory_db: str | None = None  # path to SQLite file; None = in-process

    def __post_init__(self) -> None:
        if isinstance(self.max_workers, bool) or not isinstance(self.max_workers, int) \
                or not 1 <= self.max_workers <= 256:
            raise ValueError("max_workers must be an integer between 1 and 256")
        if isinstance(self.default_retries, bool) \
                or not isinstance(self.default_retries, int) \
                or not 0 <= self.default_retries <= 100:
            raise ValueError("default_retries must be an integer between 0 and 100")
        for name in ("backoff_base_seconds", "backoff_max_seconds", "backoff_multiplier"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.backoff_base_seconds < 0 or self.backoff_max_seconds < 0:
            raise ValueError("backoff values must be >= 0")
        if self.backoff_max_seconds < self.backoff_base_seconds:
            raise ValueError("backoff_max_seconds must be >= backoff_base_seconds")
        if self.backoff_multiplier < 1:
            raise ValueError("backoff_multiplier must be >= 1")
        if not isinstance(self.jitter, bool):
            raise ValueError("jitter must be a boolean")
        if self.memory_db is not None and (
                not isinstance(self.memory_db, str) or not self.memory_db.strip()):
            raise ValueError("memory_db must be a non-empty path or null")
        if not isinstance(self.log_level, str):
            raise ValueError("log_level must be a string")
        level = self.log_level.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"invalid log_level: {self.log_level!r}")
        self.log_level = level

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OrchestratorConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**dict(data))

    @classmethod
    def from_json_file(cls, path: str | pathlib.Path) -> "OrchestratorConfig":
        text = pathlib.Path(path).read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in config file {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("config file must contain a JSON object")
        return cls.from_dict(data)

    @classmethod
    def from_env(cls, prefix: str = "AGENT_ORCH_",
                 environ: Mapping[str, str] | None = None) -> "OrchestratorConfig":
        """Read e.g. ``AGENT_ORCH_MAX_WORKERS=8``; unknown vars are ignored."""
        env = os.environ if environ is None else environ
        data: dict[str, Any] = {}
        types = {f.name: f.type for f in fields(cls)}
        for name in types:
            raw = env.get(prefix + name.upper())
            if raw is None:
                continue
            try:
                if name in {"max_workers", "default_retries"}:
                    data[name] = int(raw)
                elif name.startswith("backoff_"):
                    data[name] = float(raw)
                elif name == "jitter":
                    lowered = raw.strip().lower()
                    if lowered not in {"1", "true", "yes", "on",
                                       "0", "false", "no", "off"}:
                        raise ValueError(
                            f"{prefix}JITTER must be true/false, got {raw!r}")
                    data[name] = lowered in {"1", "true", "yes", "on"}
                else:
                    data[name] = raw
                    continue
            except ValueError as exc:
                if "JITTER" in str(exc):
                    raise
                raise ValueError(
                    f"{prefix}{name.upper()} has invalid value {raw!r}") from exc
            continue
        return cls.from_dict(data)
