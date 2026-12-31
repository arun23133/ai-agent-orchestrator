"""Stdlib HTTP API + tiny web UI for the demo pipeline and tools.

Routes:
  GET  /            HTML page (run a goal, call a tool)
  GET  /health      {"status": "ok", "version": ...}
  GET  /tools       registered tools with schemas
  POST /run         {"goal": "..."} -> results + evaluation
  POST /tools/call  {"tool": "calculator", "args": {...}} -> {"result": ...}

``handle_request`` is a pure function so routing is unit-testable without
opening a socket; ``serve`` wires it to http.server.
"""
from __future__ import annotations
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from . import __version__
from .agents import CriticAgent, ExecutorAgent, PlannerAgent, ToolAgent
from .cli import build_demo
from .evaluation import evaluate_run
from .orchestrator import Orchestrator
from .tools import ToolError, default_registry

_REGISTRY = default_registry()

_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>ai-agent-orchestrator</title></head><body>
<h1>ai-agent-orchestrator</h1>
<p>Demo pipeline: planner &rarr; executors &rarr; critic. Deterministic
example agents, no LLM calls.</p>
<input id="goal" value="Write a launch post" size="40">
<button onclick="run()">Run pipeline</button>
<pre id="out"></pre>
<script>
async function run(){
  const r = await fetch('/run',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({goal:document.getElementById('goal').value})});
  document.getElementById('out').textContent =
    JSON.stringify(await r.json(), null, 2);
}
</script></body></html>"""


def handle_request(method: str, path: str,
                   body: bytes | None = None) -> tuple[int, str, str]:
    """Route one request. Returns (status, content_type, payload)."""
    path = path.split("?")[0].rstrip("/") or "/"
    if method == "GET" and path == "/":
        return 200, "text/html; charset=utf-8", _PAGE
    if method == "GET" and path == "/health":
        return 200, "application/json", json.dumps(
            {"status": "ok", "version": __version__})
    if method == "GET" and path == "/tools":
        return 200, "application/json", json.dumps(
            {"tools": _REGISTRY.describe_all()})
    if method == "POST" and path in {"/run", "/tools/call"}:
        try:
            data: Any = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return 400, "application/json", json.dumps({"error": "invalid JSON body"})
        if not isinstance(data, dict):
            return 400, "application/json", json.dumps({"error": "body must be an object"})
        if path == "/tools/call":
            try:
                result = _REGISTRY.call(str(data.get("tool", "")), data.get("args", {}))
            except ToolError as exc:
                return 400, "application/json", json.dumps({"error": str(exc)})
            except Exception as exc:
                return 400, "application/json", json.dumps(
                    {"error": f"tool failed: {type(exc).__name__}: {exc}"})
            return 200, "application/json", json.dumps({"result": result})
        if not isinstance(data.get("goal", ""), str):
            return 400, "application/json", json.dumps({"error": "goal must be a string"})
        goal = data.get("goal", "").strip()
        if not goal or len(goal) > 2000:
            return 400, "application/json", json.dumps(
                {"error": "goal is required (max 2000 characters)"})
        orch = Orchestrator([PlannerAgent(), ExecutorAgent(), CriticAgent(),
                             ToolAgent(_REGISTRY)])
        results = orch.run(build_demo(goal))
        return 200, "application/json", json.dumps({
            "goal": goal,
            "results": [r.to_dict() for r in results],
            "evaluation": evaluate_run(results).to_dict(),
        }, default=str)
    return 404, "application/json", json.dumps(
        {"error": f"no route for {method} {path}"})


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:  # pragma: no cover
    """Blocking HTTP server (Ctrl+C to stop)."""
    class Handler(BaseHTTPRequestHandler):
        def _dispatch(self, method: str) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > 1_000_000:
                status, content_type, payload = (
                    413, "application/json",
                    json.dumps({"error": "request body too large or invalid"}))
            else:
                body = self.rfile.read(length) if length else None
                try:
                    status, content_type, payload = handle_request(method, self.path, body)
                except Exception:
                    status, content_type, payload = (
                        500, "application/json",
                        json.dumps({"error": "internal server error"}))
            encoded = payload.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        def do_GET(self) -> None: self._dispatch("GET")
        def do_POST(self) -> None: self._dispatch("POST")
        def log_message(self, *args: object) -> None: pass

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving on http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
