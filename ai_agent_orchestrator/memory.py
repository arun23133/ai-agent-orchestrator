"""Shared memory: in-process store plus persistent SQLite / JSON stores.

All three expose the same interface (set/get/require/snapshot/delete/
history) so agents never care which backend a run uses. Persistent
stores JSON-encode values and say so loudly when a value is not
JSON-serialisable, instead of silently dropping it.
"""
from __future__ import annotations
import json
import os
import pathlib
import tempfile
import sqlite3
import threading
import time
from typing import Any


_MISSING = object()


def _check_key(key: str) -> str:
    if not isinstance(key, str) or not key.strip():
        raise ValueError("memory key must be a non-empty string")
    return key


class SharedMemory:
    """Thread-safe in-process key/value store shared by agents in one run."""
    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.history: list[tuple[str, Any]] = []

    def set(self, key: str, value: Any) -> None:
        _check_key(key)
        with self._lock:
            self._data[key] = value
            self.history.append((key, value))

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def require(self, key: str) -> Any:
        with self._lock:
            if key not in self._data:
                raise KeyError(f"memory key not set: {key}")
            return self._data[key]

    def delete(self, key: str) -> bool:
        with self._lock:
            if key not in self._data:
                return False
            del self._data[key]
            return True

    def keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(k for k in self._data if k.startswith(prefix))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.history.clear()


class SQLiteMemory:
    """Persistent memory backed by SQLite (stdlib). Survives restarts.

    Values must be JSON-serialisable. Every write is also appended to a
    history table with a timestamp, so past runs stay auditable.
    """
    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS memory (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS memory_history "
            "(id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT, value TEXT, ts REAL)")
        self._conn.commit()

    @staticmethod
    def _encode(key: str, value: Any) -> str:
        try:
            return json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"SQLiteMemory value for {key!r} must be JSON-serialisable: {exc}") from exc

    def set(self, key: str, value: Any) -> None:
        _check_key(key)
        encoded = self._encode(key, value)
        with self._lock:
            self._conn.execute(
                "INSERT INTO memory(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, encoded))
            self._conn.execute(
                "INSERT INTO memory_history(key, value, ts) VALUES(?, ?, ?)",
                (key, encoded, time.time()))
            self._conn.commit()

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM memory WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def require(self, key: str) -> Any:
        sentinel = object()
        value = self.get(key, sentinel)
        if value is sentinel:
            raise KeyError(f"memory key not set: {key}")
        return value

    def delete(self, key: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memory WHERE key = ?", (key,))
            self._conn.commit()
            return cur.rowcount > 0

    def keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT key FROM memory ORDER BY key").fetchall()
        return [r[0] for r in rows if r[0].startswith(prefix)]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM memory").fetchall()
        return {k: json.loads(v) for k, v in rows}

    @property
    def history(self) -> list[tuple[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value FROM memory_history ORDER BY id").fetchall()
        return [(k, json.loads(v)) for k, v in rows]

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM memory")
            self._conn.execute("DELETE FROM memory_history")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLiteMemory":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class JsonMemory:
    """Persistent memory in one JSON file, written atomically (tmp+rename)."""
    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        self.history: list[tuple[str, Any]] = []
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt memory file {self.path}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"memory file {self.path} must contain a JSON object")
            self._data = loaded

    def _flush(self) -> None:
        # Unique tmp name so concurrent processes cannot clobber each other.
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent or "."),
                                        prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(self._data, indent=2, sort_keys=True))
            pathlib.Path(tmp_name).replace(self.path)
        except BaseException:
            pathlib.Path(tmp_name).unlink(missing_ok=True)
            raise

    def set(self, key: str, value: Any) -> None:
        _check_key(key)
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"JsonMemory value for {key!r} must be JSON-serialisable") from exc
        with self._lock:
            previous = self._data.get(key, _MISSING)
            self._data[key] = value
            try:
                self._flush()
            except BaseException:
                if previous is _MISSING:
                    self._data.pop(key, None)
                else:
                    self._data[key] = previous
                raise
            self.history.append((key, value))

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def require(self, key: str) -> Any:
        with self._lock:
            if key not in self._data:
                raise KeyError(f"memory key not set: {key}")
            return self._data[key]

    def delete(self, key: str) -> bool:
        with self._lock:
            if key not in self._data:
                return False
            previous = self._data.pop(key)
            try:
                self._flush()
            except BaseException:
                self._data[key] = previous
                raise
            return True

    def keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(k for k in self._data if k.startswith(prefix))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.history.clear()
            self._flush()
