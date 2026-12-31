"""Orchestrator: sequential + parallel runs, retries, timeouts, tracing."""
from __future__ import annotations
import concurrent.futures
import json
import logging
import pathlib
import threading
import time
from typing import Any, Callable
from .agent import Agent, Task, TaskResult
from .config import OrchestratorConfig
from .graph import TaskGraph
from .memory import SharedMemory
from .retry import RetryPolicy

logger = logging.getLogger("ai_agent_orchestrator")


class Orchestrator:
    """Runs a TaskGraph in dependency order.

    A failed task (after retries) skips its dependents instead of running
    them on missing inputs. Every event is logged and recorded in
    ``self.trace`` for JSON export. ``sleeper`` is injectable for tests.
    """
    def __init__(self, agents: dict[str, Agent] | list[Agent],
                 memory: Any | None = None,
                 config: OrchestratorConfig | None = None,
                 retry_policy: RetryPolicy | None = None,
                 sleeper: Callable[[float], None] = time.sleep) -> None:
        if isinstance(agents, (list, tuple)):
            names = [a.name for a in agents]
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate agent names: {sorted(names)}")
            agents = {a.name: a for a in agents}
        if not isinstance(agents, dict):
            raise ValueError("agents must be a list or dict of Agent")
        for key, agent in agents.items():
            if not isinstance(agent, Agent) or key != agent.name:
                raise ValueError("agent dict keys must match each agent's name")
        self.agents = agents
        self._trace_lock = threading.Lock()
        self.memory = memory if memory is not None else SharedMemory()
        self.config = config or OrchestratorConfig()
        self.retry_policy = retry_policy or RetryPolicy(
            base_seconds=self.config.backoff_base_seconds,
            max_seconds=self.config.backoff_max_seconds,
            multiplier=self.config.backoff_multiplier,
            jitter=self.config.jitter)
        self._sleeper = sleeper
        self.trace: list[dict[str, Any]] = []

    # -- internals ---------------------------------------------------------
    def _event(self, kind: str, task_id: str, **extra: Any) -> None:
        entry = {"event": kind, "task_id": task_id, "ts": time.time(), **extra}
        with self._trace_lock:
            self.trace.append(entry)
        logger.info("%s %s %s", kind, task_id, extra or "")

    def _call_agent(self, agent: Agent, task: Task) -> Any:
        if task.timeout_seconds is None:
            return agent.run(task, self.memory)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(agent.run, task, self.memory)
        try:
            return future.result(timeout=task.timeout_seconds)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(
                f"task {task.id} exceeded {task.timeout_seconds}s") from None
        finally:
            # Do not wait: a timed-out thread keeps running in the
            # background (Python cannot kill threads); its result is
            # discarded. shutdown(wait=True) here would defeat the timeout.
            pool.shutdown(wait=False)

    def _run_one(self, task: Task, results: dict[str, TaskResult]) -> TaskResult:
        blocked = [d for d in task.depends_on if not results[d].ok]
        if blocked:
            self._event("skipped", task.id, blocked_by=blocked)
            return TaskResult(task.id, ok=False, skipped=True, attempts=0,
                              error=f"skipped: dependency failed: {', '.join(blocked)}")
        agent = self.agents.get(task.agent)
        if agent is None:
            self._event("failed", task.id, error=f"unknown agent: {task.agent}")
            return TaskResult(task.id, ok=False, attempts=0,
                              error=f"unknown agent: {task.agent}")
        retries = max(task.retries, self.config.default_retries)
        started = time.perf_counter()
        last_error: str | None = None
        for attempt in range(1, retries + 2):
            delay = self.retry_policy.delay_for_attempt(attempt)
            if delay:
                self._event("retry_wait", task.id, attempt=attempt, delay=delay)
                self._sleeper(delay)
            try:
                self._event("started", task.id, attempt=attempt, agent=task.agent)
                output = self._call_agent(agent, task)
                try:
                    self.memory.set(f"result:{task.id}", output)
                except Exception as exc:
                    # Persisting the result failed (e.g. non-JSON output for
                    # SQLiteMemory). Retrying would re-run the agent's side
                    # effects, so fail the task without retrying.
                    duration = (time.perf_counter() - started) * 1000
                    error = f"memory write failed: {type(exc).__name__}: {exc}"
                    self._event("failed", task.id, error=error)
                    return TaskResult(task.id, ok=False, error=error,
                                      attempts=attempt, duration_ms=duration)
                duration = (time.perf_counter() - started) * 1000
                self._event("succeeded", task.id, attempt=attempt)
                return TaskResult(task.id, ok=True, output=output,
                                  attempts=attempt, duration_ms=duration)
            except Exception as exc:  # retry boundary: any agent failure
                last_error = f"{type(exc).__name__}: {exc}"
                self._event("attempt_failed", task.id, attempt=attempt, error=last_error)
        duration = (time.perf_counter() - started) * 1000
        self._event("failed", task.id, error=last_error)
        return TaskResult(task.id, ok=False, error=last_error,
                          attempts=retries + 1, duration_ms=duration)

    # -- public API ----------------------------------------------------------
    def run(self, graph: TaskGraph) -> list[TaskResult]:
        """Sequential run in topological order."""
        ordered = graph.order()
        results: dict[str, TaskResult] = {}
        for task in ordered:
            results[task.id] = self._run_one(task, results)
        return [results[t.id] for t in ordered]

    def run_parallel(self, graph: TaskGraph,
                     max_workers: int | None = None) -> list[TaskResult]:
        """Run independent tasks concurrently, layer by layer.

        Memory must be thread-safe (all bundled stores are). Results come
        back in topological order regardless of completion order.
        """
        workers = max_workers or self.config.max_workers
        if isinstance(workers, bool) or not isinstance(workers, int) \
                or not 1 <= workers <= 256:
            raise ValueError("max_workers must be an integer between 1 and 256")
        ordered = graph.order()
        results: dict[str, TaskResult] = {}
        for layer in graph.levels():
            runnable = []
            for task in layer:
                blocked = [d for d in task.depends_on if not results[d].ok]
                if blocked or task.agent not in self.agents:
                    results[task.id] = self._run_one(task, results)
                else:
                    runnable.append(task)
            if runnable:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(self._run_one, t, results): t
                               for t in runnable}
                    for future in concurrent.futures.as_completed(futures):
                        result = future.result()
                        results[result.task_id] = result
        return [results[t.id] for t in ordered]

    def export_trace(self, path: str | pathlib.Path | None = None) -> str:
        """JSON trace of the last run(s); optionally written to ``path``."""
        text = json.dumps({"events": self.trace}, indent=2, default=str)
        if path is not None:
            pathlib.Path(path).write_text(text, encoding="utf-8")
        return text
