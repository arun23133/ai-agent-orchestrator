"""Example agents (deterministic, no LLM calls — bring your own model)."""
from __future__ import annotations
import re
from .agent import Agent
from .tools import ToolRegistry, default_registry


class PlannerAgent(Agent):
    """Splits a goal string into Research/Draft/Review steps in memory."""
    def __init__(self, name: str = "planner") -> None:
        super().__init__(name, description="Goal -> ordered plan steps")
    def run(self, task, memory):
        goal = str(task.payload.get("goal", task.title)).strip()
        if not goal:
            raise ValueError("planner needs a non-empty goal")
        custom = task.payload.get("steps")
        if custom is not None and (isinstance(custom, str)
                                   or not isinstance(custom, (list, tuple))
                                   or not all(isinstance(s, str) and s.strip()
                                              for s in custom)):
            raise ValueError("payload['steps'] must be a list of non-empty strings")
        steps = list(custom) if custom else [
            f"Research: {goal}", f"Draft: {goal}", f"Review: {goal}"]
        memory.set("plan", steps)
        return steps


class ExecutorAgent(Agent):
    """Executes one plan step (payload['step_index'], default 0)."""
    def __init__(self, name: str = "executor") -> None:
        super().__init__(name, description="Executes one planned step")
    def run(self, task, memory):
        plan = memory.require("plan")
        idx = int(task.payload.get("step_index", 0))
        if not 0 <= idx < len(plan):
            raise IndexError(f"step_index {idx} out of range for plan of {len(plan)}")
        done = memory.get("completed", []) + [plan[idx]]
        memory.set("completed", done)
        return f"done: {plan[idx]}"


class CriticAgent(Agent):
    """Approves only when every planned step was completed."""
    def __init__(self, name: str = "critic") -> None:
        super().__init__(name, description="Verifies plan completion")
    def run(self, task, memory):
        plan, done = memory.require("plan"), memory.get("completed", [])
        missing = [s for s in plan if s not in done]
        verdict = "approved" if not missing else f"rejected: missing {missing}"
        memory.set("verdict", verdict)
        return verdict


class ToolAgent(Agent):
    """Calls a registered tool: payload {'tool': name, 'args': {...}}."""
    def __init__(self, registry: ToolRegistry | None = None,
                 name: str = "tool") -> None:
        super().__init__(name, description="Dispatches to the tool registry")
        self.registry = registry or default_registry()
    def run(self, task, memory):
        tool = task.payload.get("tool")
        if not tool:
            raise ValueError("tool agent needs payload['tool']")
        result = self.registry.call(tool, task.payload.get("args", {}))
        memory.set(f"tool:{tool}", result)
        return result


class SummarizerAgent(Agent):
    """Extractive summary: first sentence of each paragraph, capped."""
    def __init__(self, name: str = "summarizer") -> None:
        super().__init__(name, description="Extractive text summary")
    def run(self, task, memory):
        text = task.payload.get("text") or memory.get("document", "")
        if not str(text).strip():
            raise ValueError("summarizer needs payload['text'] or memory['document']")
        max_sentences = task.payload.get("max_sentences", 3)
        if isinstance(max_sentences, bool) or not isinstance(max_sentences, int) \
                or max_sentences < 1:
            raise ValueError("max_sentences must be a positive integer")
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text)) if s.strip()]
        summary = " ".join(sentences[:max_sentences])
        memory.set("summary", summary)
        return summary
