"""Dependency graph: validation, topological order, parallel levels."""
from __future__ import annotations
from typing import Any, Iterable
from .agent import Task

class CycleError(ValueError):
    """Raised when task dependencies form a cycle."""

class TaskGraph:
    """A set of tasks with dependency edges. Validated before any run."""
    def __init__(self, tasks: Iterable[Task] | None = None) -> None:
        self._tasks: dict[str, Task] = {}
        for task in tasks or []:
            self.add(task)

    def add(self, task: Task) -> Task:
        if not isinstance(task, Task):
            raise TypeError("add() expects a Task")
        if task.id in self._tasks:
            raise ValueError(f"duplicate task id: {task.id}")
        self._tasks[task.id] = task
        return task

    def remove(self, task_id: str) -> Task:
        """Remove a task; dependents keep a dangling dep (validate() flags it)."""
        return self._tasks.pop(task_id)

    def get(self, task_id: str) -> Task:
        return self._tasks[task_id]

    def tasks(self) -> list[Task]:
        return list(self._tasks.values())

    def __len__(self) -> int: return len(self._tasks)
    def __contains__(self, task_id: object) -> bool: return task_id in self._tasks
    def __iter__(self): return iter(self._tasks.values())

    def validate(self) -> None:
        """Raise KeyError on unknown deps, CycleError on cycles."""
        for t in self._tasks.values():
            for dep in t.depends_on:
                if dep not in self._tasks:
                    raise KeyError(f"task {t.id!r} depends on unknown task {dep!r}")
        self.order()  # cycle check

    def order(self) -> list[Task]:
        """Topological order (Kahn's algorithm); stable for equal-rank tasks."""
        for t in self._tasks.values():
            for dep in t.depends_on:
                if dep not in self._tasks:
                    raise KeyError(f"task {t.id!r} depends on unknown task {dep!r}")
        indegree = {tid: len(t.depends_on) for tid, t in self._tasks.items()}
        ready = [tid for tid, d in indegree.items() if d == 0]
        result: list[Task] = []
        while ready:
            tid = ready.pop(0)
            result.append(self._tasks[tid])
            for other in self._tasks.values():
                if tid in other.depends_on:
                    indegree[other.id] -= 1
                    if indegree[other.id] == 0:
                        ready.append(other.id)
        if len(result) != len(self._tasks):
            stuck = sorted(set(self._tasks) - {t.id for t in result})
            raise CycleError(f"dependency cycle involving: {', '.join(stuck)}")
        return result

    def levels(self) -> list[list[Task]]:
        """Tasks grouped into layers; tasks in one layer may run in parallel."""
        self.validate()
        done: set[str] = set()
        remaining = dict(self._tasks)
        layers: list[list[Task]] = []
        while remaining:
            layer = [t for t in remaining.values()
                     if all(d in done for d in t.depends_on)]
            if not layer:  # pragma: no cover - validate() already raised
                raise CycleError("dependency cycle")
            layers.append(layer)
            for t in layer:
                done.add(t.id)
                del remaining[t.id]
        return layers

    def dependents(self, task_id: str) -> list[str]:
        """Direct dependents of a task."""
        return [t.id for t in self._tasks.values() if task_id in t.depends_on]

    def descendants(self, task_id: str) -> list[str]:
        """All transitive dependents (what a failure would skip)."""
        seen: list[str] = []
        queue = self.dependents(task_id)
        while queue:
            current = queue.pop(0)
            if current not in seen:
                seen.append(current)
                queue.extend(self.dependents(current))
        return seen

    def to_dict(self) -> dict[str, Any]:
        return {"tasks": [t.to_dict() for t in self._tasks.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskGraph":
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
            raise ValueError("graph data must be {'tasks': [...]}")
        graph = cls(Task.from_dict(item) for item in data["tasks"])
        graph.validate()
        return graph
