import sys, pathlib, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ai_agent_orchestrator import Agent, CycleError, Orchestrator, SharedMemory, Task, TaskGraph
from ai_agent_orchestrator.agents import CriticAgent, ExecutorAgent, PlannerAgent
from ai_agent_orchestrator.cli import build_demo, main

class GraphTests(unittest.TestCase):
    def test_topological_order(self):
        g = TaskGraph()
        g.add(Task("c", "C", "a", depends_on=["b"]))
        g.add(Task("a", "A", "a")); g.add(Task("b", "B", "a", depends_on=["a"]))
        self.assertEqual([t.id for t in g.order()], ["a", "b", "c"])
    def test_cycle_detected(self):
        g = TaskGraph()
        g.add(Task("a", "A", "x", depends_on=["b"])); g.add(Task("b", "B", "x", depends_on=["a"]))
        with self.assertRaises(CycleError): g.order()
    def test_unknown_dependency(self):
        g = TaskGraph(); g.add(Task("a", "A", "x", depends_on=["ghost"]))
        with self.assertRaises(KeyError): g.order()
    def test_duplicate_id(self):
        g = TaskGraph(); g.add(Task("a", "A", "x"))
        with self.assertRaises(ValueError): g.add(Task("a", "A2", "x"))

class RunTests(unittest.TestCase):
    def test_demo_pipeline_approved(self):
        orch = Orchestrator([PlannerAgent(), ExecutorAgent(), CriticAgent()])
        results = orch.run(build_demo("Write a launch post"))
        self.assertTrue(all(r.ok for r in results))
        self.assertEqual(results[-1].output, "approved")
        self.assertEqual(len(orch.memory.get("completed")), 3)
    def test_retry_then_success(self):
        calls = {"n": 0}
        def flaky(task, memory):
            calls["n"] += 1
            if calls["n"] < 3: raise RuntimeError("boom")
            return "ok"
        g = TaskGraph(); g.add(Task("t", "T", "flaky", retries=2))
        [r] = Orchestrator([Agent("flaky", flaky)]).run(g)
        self.assertTrue(r.ok); self.assertEqual(r.attempts, 3)
    def test_failure_skips_dependents(self):
        def bad(task, memory): raise ValueError("nope")
        g = TaskGraph()
        g.add(Task("a", "A", "bad")); g.add(Task("b", "B", "bad", depends_on=["a"]))
        results = Orchestrator([Agent("bad", bad)]).run(g)
        self.assertFalse(results[0].ok)
        self.assertIn("skipped", results[1].error); self.assertEqual(results[1].attempts, 0)
    def test_unknown_agent(self):
        g = TaskGraph(); g.add(Task("a", "A", "ghost"))
        [r] = Orchestrator([]).run(g)
        self.assertFalse(r.ok); self.assertIn("unknown agent", r.error)
    def test_memory_roundtrip(self):
        m = SharedMemory(); m.set("k", 42)
        self.assertEqual(m.require("k"), 42); self.assertEqual(m.snapshot(), {"k": 42})
        with self.assertRaises(KeyError): m.require("missing")
    def test_cli_exit_zero(self):
        self.assertEqual(main(["Test", "goal"]), 0)

if __name__ == "__main__":
    unittest.main()
