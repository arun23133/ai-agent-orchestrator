"""A small, validated tool registry agents can call.

Tools are plain callables with a declared argument schema (required /
optional names + types). The registry validates arguments *before* the
call, so a malformed agent request fails with a clear message instead of
a stack trace from inside the tool. Built-in tools are deterministic and
offline; register your own (search, HTTP, DB) the same way.
"""
from __future__ import annotations

import ast
import json
import operator
import math
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable


class ToolError(ValueError):
    """Raised for unknown tools or invalid tool arguments."""


@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    description: str = ""
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    arg_types: dict[str, type] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("tool name must be a non-empty string")
        if not callable(self.fn):
            raise ValueError("tool fn must be callable")
        for field_name in ("required", "optional"):
            value = getattr(self, field_name)
            if isinstance(value, str) or not isinstance(value, (list, tuple)) \
                    or not all(isinstance(v, str) and v for v in value):
                raise ValueError(f"{field_name} must be a list of argument names")
            setattr(self, field_name, tuple(value))
        overlap = set(self.required) & set(self.optional)
        if overlap:
            raise ValueError(f"args both required and optional: {sorted(overlap)}")

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ToolError(f"tool {self.name}: arguments must be a dict")
        missing = [a for a in self.required if a not in args]
        if missing:
            raise ToolError(f"tool {self.name}: missing arguments {missing}")
        allowed = set(self.required) | set(self.optional)
        if allowed:
            extra = set(args) - allowed
            if extra:
                raise ToolError(f"tool {self.name}: unknown arguments {sorted(extra)}")
        for name, expected in self.arg_types.items():
            if name in args and (isinstance(args[name], bool) and expected is int
                                 or not isinstance(args[name], expected)):
                raise ToolError(
                    f"tool {self.name}: argument {name!r} must be "
                    f"{expected.__name__}, got {type(args[name]).__name__}")
        return args

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "required": list(self.required), "optional": list(self.optional)}


class ToolRegistry:
    """Name -> Tool map with validated dispatch and call accounting."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self.call_counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def register(self, tool: Tool, *, replace: bool = False) -> Tool:
        if tool.name in self._tools and not replace:
            raise ToolError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def tool(self, name: str, description: str = "",
             required: tuple[str, ...] = (), optional: tuple[str, ...] = (),
             arg_types: dict[str, type] | None = None) -> Callable:
        """Decorator form of :meth:`register`."""
        def wrap(fn: Callable) -> Callable:
            self.register(Tool(name, fn, description, required, optional,
                               arg_types or {}))
            return fn
        return wrap

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(
                f"unknown tool: {name!r}. Available: {sorted(self._tools)}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe_all(self) -> list[dict[str, Any]]:
        return [self._tools[n].describe() for n in self.names()]

    def call(self, name: str, args: dict[str, Any] | None = None) -> Any:
        tool = self.get(name)
        clean = tool.validate(args or {})
        with self._lock:
            self.call_counts[name] = self.call_counts.get(name, 0) + 1
        return tool.fn(**clean)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)


# --- built-in deterministic tools -------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


_MAX_ABS_RESULT = 1e15


def _check_number(value: float) -> float:
    if isinstance(value, bool) or isinstance(value, complex) \
            or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or abs(value) > _MAX_ABS_RESULT:
        raise ToolError("calculator: result out of supported range")
    return value


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return _check_number(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            # 9**9**9 would otherwise burn CPU/memory building a huge int.
            raise ToolError("calculator: exponent too large")
        try:
            return _check_number(_OPS[type(node.op)](left, right))
        except ToolError:
            raise
        except (ArithmeticError, OverflowError, ValueError) as exc:
            raise ToolError(f"calculator: {exc}") from exc
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _check_number(_OPS[type(node.op)](_safe_eval(node.operand)))
    raise ToolError("calculator: only numbers and + - * / // % ** are allowed")


def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression without ``eval``."""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("calculator: expression is required")
    if len(expression) > 200:
        raise ToolError("calculator: expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise ToolError(f"calculator: invalid expression: {exc}") from exc
    return _safe_eval(tree)


def word_count(text: str) -> dict[str, int]:
    words = re.findall(r"\S+", text)
    return {"words": len(words), "characters": len(text),
            "sentences": len(re.findall(r"[.!?]+", text))}


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "untitled"


def json_extract(document: str, path: str) -> Any:
    """Extract ``a.b.0.c`` from a JSON document string.

    Keys containing dots cannot be addressed by this dotted syntax.
    """
    if not isinstance(document, str) or not isinstance(path, str) or not path.strip():
        raise ToolError("json_extract: document and a non-empty path are required")
    if len(document) > 1_000_000:
        raise ToolError("json_extract: document too large")
    try:
        current: Any = json.loads(document)
    except json.JSONDecodeError as exc:
        raise ToolError(f"json_extract: invalid JSON: {exc}") from exc
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise ToolError(f"json_extract: path not found at {part!r}")
    return current


def default_registry() -> ToolRegistry:
    """Registry pre-loaded with the offline built-in tools."""
    reg = ToolRegistry()
    reg.register(Tool("calculator", calculator, "Safe arithmetic evaluator",
                      required=("expression",), arg_types={"expression": str}))
    reg.register(Tool("word_count", word_count, "Words/characters/sentences",
                      required=("text",), arg_types={"text": str}))
    reg.register(Tool("slugify", slugify, "URL-safe slug from text",
                      required=("text",), arg_types={"text": str}))
    reg.register(Tool("json_extract", json_extract, "Dotted-path JSON lookup",
                      required=("document", "path"),
                      arg_types={"document": str, "path": str}))
    return reg
