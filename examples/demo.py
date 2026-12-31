"""Demo: pipeline + tools + persistent memory + evaluation (demo data)."""
import pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ai_agent_orchestrator import (SQLiteMemory, Orchestrator, default_registry,
                                   evaluate_run)
from ai_agent_orchestrator.agents import CriticAgent, ExecutorAgent, PlannerAgent
from ai_agent_orchestrator.cli import build_demo

registry = default_registry()
print("Tools:", ", ".join(registry.names()))
print("calculator (12+8)*3 =", registry.call("calculator", {"expression": "(12+8)*3"}))

with tempfile.TemporaryDirectory() as tmp:
    memory = SQLiteMemory(pathlib.Path(tmp) / "demo.db")  # demo data, temp file
    orch = Orchestrator([PlannerAgent(), ExecutorAgent(), CriticAgent()], memory=memory)
    results = orch.run(build_demo("Write a launch post"))
    for r in results:
        print(f"[{'OK ' if r.ok else 'FAIL'}] {r.task_id}: {r.output if r.ok else r.error}")
    print("Evaluation:", evaluate_run(results, {"review": "approved"}).summary())
    print("Persisted keys:", memory.keys())
    memory.close()
