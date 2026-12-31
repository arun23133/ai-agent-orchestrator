# AI Agent Orchestrator

**The dependency-aware orchestration core for multi-agent AI systems — ordering, retries, tools, memory and evaluation, with zero dependencies.**

Dependency-aware multi-agent task orchestration in pure Python: task graph
with topological ordering and parallel layers, validated tool registry,
persistent memory (SQLite/JSON), retry with exponential backoff, per-task
timeouts, run evaluation/scoring, JSON trace export, config (env/JSON),
CLI and a stdlib HTTP API + web UI. No dependencies, no API keys: bring
your own agents (an agent is just a callable or a subclass).

## Problem

Multi-agent demos usually hard-code call order in a script. When steps gain
dependencies, retries, tools, or a critic that must run last, that script
turns into spaghetti and failures silently feed missing inputs downstream.
This is the small, testable core that fixes ordering, failure, tool-call
and persistence semantics.

## Features

1. `TaskGraph` — dependencies, Kahn topological sort, cycle/unknown-dep
   detection, parallel `levels()`, `descendants()`, JSON round-trip
2. `Orchestrator.run()` — dependency order, skip dependents of failures
3. `Orchestrator.run_parallel()` — independent tasks concurrently by layer
4. Retry with exponential backoff + jitter (`RetryPolicy`, injectable sleeper)
5. Per-task timeouts (`timeout_seconds`)
6. `ToolRegistry` — schema-validated tool calls, decorator registration,
   call accounting; built-ins: safe calculator (AST, no `eval`),
   word count, slugify, JSON path extract
7. `SharedMemory` — thread-safe in-process store with history/snapshots
8. `SQLiteMemory` — persistent memory + timestamped write history
9. `JsonMemory` — persistent memory, atomic tmp+rename writes
10. `evaluate_run()` — success rate, 0–100 score, grade, retried/slowest
    task, expected-output assertions (exact or predicate)
11. JSON run trace export (started/succeeded/failed/skipped/retry events)
12. `OrchestratorConfig` — validated config from dict, JSON file or env vars
13. Example agents: Planner, Executor, Critic, ToolAgent, SummarizerAgent
14. HTTP API + web UI (`--serve`): `/health`, `/tools`, `POST /run`,
    `POST /tools/call`
15. CLI: demo goal, `--parallel`, `--memory-db`, `--config`, `--graph`
    (run a graph from JSON), `--tool/--tools`, `--evaluate`, `--export-trace`
16. Input validation, logging, type hints; 59-test `unittest` suite; CI

## Quickstart

```bash
git clone https://github.com/arun23133/ai-agent-orchestrator.git
cd ai-agent-orchestrator
python3 -m ai_agent_orchestrator "Write a launch post" --evaluate
python3 -m ai_agent_orchestrator.cli --tool calculator --tool-args '{"expression":"(12+8)*3"}'
python3 examples/demo.py
python3 -m unittest discover -s tests -v
```

Real output:

```
[OK ] plan: ['Research: Write a launch post', 'Draft: Write a launch post', 'Review: Write a launch post']
[OK ] step0: done: Research: Write a launch post
[OK ] step1: done: Draft: Write a launch post
[OK ] step2: done: Review: Write a launch post
[OK ] review: approved
Evaluation: 5/5 ok, 0 failed, 0 skipped; score 100.0/100 (grade A)
60
```

Library use:

```python
from ai_agent_orchestrator import (Agent, Orchestrator, SQLiteMemory,
                                   Task, TaskGraph, evaluate_run)

graph = TaskGraph()
graph.add(Task("fetch", "Fetch data", "worker"))
graph.add(Task("report", "Write report", "worker",
               depends_on=["fetch"], retries=2, timeout_seconds=30))

worker = Agent("worker", lambda task, memory: f"finished {task.id}")
with SQLiteMemory("memory.db") as memory:
    results = Orchestrator([worker], memory=memory).run_parallel(graph)
print(evaluate_run(results).summary())
```

Web UI/API: `python3 -m ai_agent_orchestrator.cli --serve --port 8000`
then open http://127.0.0.1:8000 or `POST /run {"goal": "..."}`.

## Architecture

```
ai_agent_orchestrator/
  agent.py         Task, TaskResult, Agent (validated value objects)
  graph.py         TaskGraph: order, levels, descendants, JSON
  orchestrator.py  sequential + parallel runs, retries, timeouts, trace
  retry.py         RetryPolicy: exponential backoff + jitter
  tools.py         ToolRegistry + safe built-in tools
  memory.py        SharedMemory / SQLiteMemory / JsonMemory
  evaluation.py    evaluate_run scoring + expectations
  config.py        OrchestratorConfig (dict/JSON/env)
  agents.py        Planner / Executor / Critic / Tool / Summarizer
  server.py        stdlib HTTP API + web page (pure, testable router)
  cli.py           command-line entry point
tests/             59 unittests (graph, tools, memory, retry, API, CLI, QA regressions)
examples/demo.py   tools + persistent pipeline + evaluation demo
```

## Limitations (honest)

- Example agents are deterministic templates, not LLM calls; wiring a
  model API is left to your agent implementation.
- Parallelism is threads in one process (fine for I/O-bound agents;
  CPU-bound agents hit the GIL). No distributed scheduling.
- A timed-out task's thread keeps running in the background (Python
  cannot kill threads); its result is discarded.
- Persistent memory values must be JSON-serialisable (enforced loudly).
- The HTTP API has no auth — localhost/demo use, put a proxy in front
  for anything real. Request bodies are capped at 1 MB.
- `default_retries` in config is a floor: a task's effective retries are
  `max(task.retries, default_retries)`.
- The built-in calculator rejects results above 1e15 and exponents above
  100, so it cannot be used for big-integer arithmetic.

## Roadmap

- [ ] Async executor variant
- [ ] Optional LLM-backed example agent behind a bring-your-own-key extra
- [ ] Graph visualisation export (DOT/Mermaid)

## Contributing

Keep the core stdlib-only, add a test for every behaviour change, and run
`python3 -m unittest discover -s tests` before opening a PR.

## License

MIT — see [LICENSE](LICENSE). Built by [Arun Patil](https://github.com/arun23133).
