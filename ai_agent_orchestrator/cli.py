"""CLI: demo pipeline, tools, graph-from-JSON, evaluation, web server."""
from __future__ import annotations
import argparse
import json
import logging
import pathlib
import sys
from .agent import Task
from .agents import CriticAgent, ExecutorAgent, PlannerAgent, SummarizerAgent, ToolAgent
from .config import OrchestratorConfig
from .evaluation import evaluate_run
from .graph import TaskGraph
from .memory import SQLiteMemory
from .orchestrator import Orchestrator
from .tools import ToolError, default_registry


def build_demo(goal: str) -> TaskGraph:
    """planner -> 3 executors -> critic graph for ``goal``."""
    if not goal or not goal.strip():
        raise ValueError("goal must be non-empty")
    g = TaskGraph()
    g.add(Task("plan", f"Plan: {goal}", "planner", payload={"goal": goal}))
    for i in range(3):
        deps = ["plan"] if i == 0 else [f"step{i-1}"]
        g.add(Task(f"step{i}", f"Execute step {i+1}", "executor",
                   payload={"step_index": i}, depends_on=deps))
    g.add(Task("review", "Critique the work", "critic", depends_on=["step2"]))
    return g


def _agents() -> list:
    return [PlannerAgent(), ExecutorAgent(), CriticAgent(),
            ToolAgent(), SummarizerAgent()]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="ai-agent-orchestrator",
        description="Dependency-aware multi-agent orchestration demo + tools.")
    p.add_argument("goal", nargs="*", default=["Write a launch post"],
                   help="goal for the planner (default: Write a launch post)")
    p.add_argument("--parallel", action="store_true",
                   help="run independent tasks concurrently")
    p.add_argument("--memory-db", metavar="PATH",
                   help="persist shared memory in this SQLite file")
    p.add_argument("--config", metavar="PATH", help="JSON config file")
    p.add_argument("--export-trace", metavar="PATH", help="write JSON run trace")
    p.add_argument("--evaluate", action="store_true", help="print run evaluation")
    p.add_argument("--tools", action="store_true", help="list tools and exit")
    p.add_argument("--tool", metavar="NAME", help="call one tool and exit")
    p.add_argument("--tool-args", metavar="JSON", default="{}",
                   help="JSON arguments for --tool")
    p.add_argument("--graph", metavar="PATH",
                   help="run a task graph from a JSON file ({'tasks': [...]})")
    p.add_argument("--serve", action="store_true", help="start the web UI/API")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--verbose", action="store_true", help="DEBUG logging")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if not 0 <= args.port <= 65535:
        print("error: --port must be between 0 and 65535", file=sys.stderr)
        return 2
    registry = default_registry()
    if args.tools:
        for tool in registry.describe_all():
            print(f"{tool['name']}: {tool['description']} "
                  f"(required: {', '.join(tool['required']) or '-'})")
        return 0
    if args.tool:
        try:
            result = registry.call(args.tool, json.loads(args.tool_args))
        except (ToolError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, default=str))
        return 0
    if args.serve:
        from .server import serve
        serve(port=args.port)
        return 0

    try:
        config = (OrchestratorConfig.from_json_file(args.config)
                  if args.config else OrchestratorConfig())
        if args.graph:
            data = json.loads(pathlib.Path(args.graph).read_text(encoding="utf-8"))
            graph = TaskGraph.from_dict(data)
        else:
            graph = build_demo(" ".join(args.goal))
        if not args.verbose:
            logging.getLogger().setLevel(getattr(logging, config.log_level))
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    memory_path = args.memory_db or config.memory_db
    try:
        memory = SQLiteMemory(memory_path) if memory_path else None
    except Exception as exc:
        print(f"error: cannot open memory db {memory_path}: {exc}", file=sys.stderr)
        return 2
    orch = Orchestrator(_agents(), memory=memory, config=config)
    try:
        results = orch.run_parallel(graph) if args.parallel else orch.run(graph)
    finally:
        if isinstance(memory, SQLiteMemory):
            memory.close()
    for r in results:
        mark = "OK " if r.ok else ("SKIP" if r.skipped else "FAIL")
        print(f"[{mark}] {r.task_id}: {r.output if r.ok else r.error}")
    if args.evaluate:
        print("Evaluation:", evaluate_run(results).summary())
    if args.export_trace:
        try:
            orch.export_trace(args.export_trace)
        except OSError as exc:
            print(f"error: cannot write trace: {exc}", file=sys.stderr)
            return 2
        print(f"Trace written to {args.export_trace}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
