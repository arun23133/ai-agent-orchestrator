"""Retry policy with exponential backoff and optional jitter."""
from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass


@dataclass
class RetryPolicy:
    """Delay before retry *n* (1-based): base * multiplier**(n-1), capped.

    Jitter multiplies the delay by a factor in [0.5, 1.0] so fleets of
    workers do not retry in lockstep. Pass ``seed`` for reproducibility.
    """

    base_seconds: float = 0.1
    max_seconds: float = 5.0
    multiplier: float = 2.0
    jitter: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("base_seconds", "max_seconds", "multiplier"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.base_seconds < 0 or self.max_seconds < 0:
            raise ValueError("backoff values must be >= 0")
        if self.max_seconds < self.base_seconds:
            raise ValueError("max_seconds must be >= base_seconds")
        if self.multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        if not isinstance(self.jitter, bool):
            raise ValueError("jitter must be a boolean")
        self._rng = random.Random(self.seed)
        self._rng_lock = threading.Lock()

    def delay_for_attempt(self, attempt: int) -> float:
        """Seconds to wait before attempt ``attempt`` (>= 2 means a retry)."""
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("attempt must be an integer >= 1")
        if attempt == 1 or self.base_seconds == 0:
            return 0.0
        delay = min(self.max_seconds,
                    self.base_seconds * self.multiplier ** (attempt - 2))
        if self.jitter:
            with self._rng_lock:
                delay *= 0.5 + self._rng.random() * 0.5
        return round(delay, 6)

    @classmethod
    def no_delay(cls) -> "RetryPolicy":
        return cls(base_seconds=0.0, max_seconds=0.0, jitter=False)
