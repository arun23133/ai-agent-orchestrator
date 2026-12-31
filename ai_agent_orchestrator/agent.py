"""Core value objects: Task, TaskResult and the Agent base class."""
from __future__ import annotations
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

def _require_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()

@dataclass
class Task:
    """One unit of work. ``depends_on`` holds ids that must finish first.

    ``retries`` = extra attempts after the first failure.
    ``timeout_seconds`` optionally bounds a single attempt.
    """
    id: str
    title: str
    agent: str
    payload: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    retries: int = 0
    timeout_seconds: float | None = None
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.id = _require_text(self.id, "task id")
        self.title = _require_text(self.title, "task title")
        self.agent = _require_text(self.agent, "task agent")
        if not isinstance(self.payload, dict):
            raise TypeError("payload must be a dict")
        for field_name in ("depends_on", "tags"):
            value = getattr(self, field_name)
            if isinstance(value, str) or not isinstance(value, (list, tuple)) \
                    or not all(isinstance(v, str) and v.strip() for v in value):
                raise ValueError(f"{field_name} must be a list of non-empty strings")
            setattr(self, field_name, list(value))
        if self.id in self.depends_on:
            raise ValueError(f"task {self.id!r} cannot depend on itself")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"task {self.id!r} has duplicate dependencies")
        if isinstance(self.retries, bool) or not isinstance(self.retries, int) \
                or not 0 <= self.retries <= 100:
            raise ValueError("retries must be an integer between 0 and 100")
        if self.timeout_seconds is not None and (
                isinstance(self.timeout_seconds, bool)
                or not isinstance(self.timeout_seconds, (int, float))
                or not math.isfinite(self.timeout_seconds)
                or self.timeout_seconds <= 0):
            raise ValueError("timeout_seconds must be a positive finite number")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        if not isinstance(data, dict):
            raise TypeError("task data must be a dict")
        known = {"id","title","agent","payload","depends_on","retries","timeout_seconds","tags"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown task fields: {sorted(unknown)}")
        return cls(**data)

@dataclass
class TaskResult:
    """Outcome of one task: success, output/error, attempts, timing."""
    task_id: str
    ok: bool
    output: Any = None
    error: str | None = None
    attempts: int = 1
    duration_ms: float = 0.0
    skipped: bool = False

    def __post_init__(self) -> None:
        if self.skipped and self.ok:
            raise ValueError("a skipped result cannot be ok")
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int) \
                or self.attempts < 0:
            raise ValueError("attempts must be a non-negative integer")

    @property
    def status(self) -> str:
        return "skipped" if self.skipped else ("ok" if self.ok else "failed")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status
        if not isinstance(self.output, (str,int,float,bool,list,dict,type(None))):
            data["output"] = repr(self.output)
        return data

class Agent:
    """Base class. Subclass and override ``run``, or pass a callable."""
    def __init__(self, name: str, fn: Callable | None = None, description: str = "") -> None:
        self.name = _require_text(name, "agent name")
        if not isinstance(description, str):
            raise TypeError("description must be a string")
        if fn is not None and not callable(fn):
            raise TypeError("fn must be callable")
        self.description = description
        self._fn = fn
    def run(self, task: Task, memory: Any) -> Any:
        if self._fn is None:
            raise NotImplementedError(f"{type(self).__name__} must override run() or pass fn=")
        return self._fn(task, memory)
    def describe(self) -> dict[str, str]:
        return {"name": self.name, "description": self.description, "type": type(self).__name__}
