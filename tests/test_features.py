import json, pathlib, sys, tempfile, time, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ai_agent_orchestrator import (Agent, JsonMemory, Orchestrator,
    OrchestratorConfig, RetryPolicy, SQLiteMemory, Task, TaskGraph,
    ToolError, default_registry, evaluate_run)
from ai_agent_orchestrator.agents import SummarizerAgent, ToolAgent
from ai_agent_orchestrator.cli import build_demo, main
from ai_agent_orchestrator.server import handle_request

class TaskValidationTests(unittest.TestCase):
    def test_empty_id_rejected(self):
        with self.assertRaises(ValueError): Task("", "t", "a")
    def test_self_dependency_rejected(self):
        with self.assertRaises(ValueError): Task("x", "t", "a", depends_on=["x"])
    def test_negative_retries_rejected(self):
        with self.assertRaises(ValueError): Task("x", "t", "a", retries=-1)
    def test_round_trip_dict(self):
        t = Task("x", "t", "a", payload={"k": 1}, retries=2, tags=["demo"])
        self.assertEqual(Task.from_dict(t.to_dict()), t)
    def test_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            Task.from_dict({"id": "x", "title": "t", "agent": "a", "bogus": 1})

class GraphTests(unittest.TestCase):
    def _diamond(self):
        g = TaskGraph()
        g.add(Task("a", "A", "w")); g.add(Task("b", "B", "w", depends_on=["a"]))
        g.add(Task("c", "C", "w", depends_on=["a"]))
        g.add(Task("d", "D", "w", depends_on=["b", "c"]))
        return g
    def test_levels(self):
        levels = [[t.id for t in layer] for layer in self._diamond().levels()]
        self.assertEqual(levels, [["a"], ["b", "c"], ["d"]])
    def test_descendants(self):
        self.assertEqual(sorted(self._diamond().descendants("a")), ["b", "c", "d"])
    def test_graph_json_round_trip(self):
        g = TaskGraph.from_dict(self._diamond().to_dict())
        self.assertEqual(len(g), 4)
    def test_remove_and_validate(self):
        g = self._diamond(); g.remove("a")
        with self.assertRaises(KeyError): g.validate()

class ToolTests(unittest.TestCase):
    def setUp(self): self.reg = default_registry()
    def test_calculator(self):
        self.assertEqual(self.reg.call("calculator", {"expression": "(2+3)*4"}), 20)
    def test_calculator_rejects_code(self):
        with self.assertRaises(ToolError):
            self.reg.call("calculator", {"expression": "__import__('os')"})
    def test_missing_arg(self):
        with self.assertRaises(ToolError): self.reg.call("slugify", {})
    def test_unknown_tool_lists_available(self):
        with self.assertRaises(ToolError): self.reg.call("nope", {})
    def test_wrong_type(self):
        with self.assertRaises(ToolError): self.reg.call("slugify", {"text": 5})
    def test_slugify_and_word_count_and_json(self):
        self.assertEqual(self.reg.call("slugify", {"text": "Hello World!"}), "hello-world")
        self.assertEqual(self.reg.call("word_count", {"text": "one two."})["words"], 2)
        self.assertEqual(self.reg.call("json_extract",
            {"document": '{"a":[{"b":7}]}', "path": "a.0.b"}), 7)
    def test_duplicate_registration(self):
        from ai_agent_orchestrator import Tool
        with self.assertRaises(ToolError):
            self.reg.register(Tool("slugify", lambda text: text))

class MemoryTests(unittest.TestCase):
    def test_sqlite_persists_across_instances(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "m.db"
            with SQLiteMemory(path) as m:
                m.set("plan", ["a", "b"]); m.set("n", 3)
            with SQLiteMemory(path) as m2:
                self.assertEqual(m2.require("plan"), ["a", "b"])
                self.assertEqual(m2.keys(), ["n", "plan"])
                self.assertTrue(m2.delete("n")); self.assertFalse(m2.delete("n"))
                self.assertEqual(len(m2.history), 2)
    def test_sqlite_rejects_unserialisable(self):
        with tempfile.TemporaryDirectory() as d:
            with SQLiteMemory(pathlib.Path(d) / "m.db") as m:
                with self.assertRaises(TypeError): m.set("x", object())
    def test_json_memory_atomic_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "m.json"
            JsonMemory(path).set("k", {"v": 1})
            self.assertEqual(JsonMemory(path).require("k"), {"v": 1})

class RetryAndConfigTests(unittest.TestCase):
    def test_backoff_grows_and_caps(self):
        p = RetryPolicy(base_seconds=0.1, max_seconds=0.25, jitter=False)
        self.assertEqual([p.delay_for_attempt(i) for i in (1, 2, 3, 4)],
                         [0.0, 0.1, 0.2, 0.25])
    def test_jitter_seeded_reproducible(self):
        a = RetryPolicy(seed=7).delay_for_attempt(3)
        b = RetryPolicy(seed=7).delay_for_attempt(3)
        self.assertEqual(a, b)
    def test_config_validation(self):
        with self.assertRaises(ValueError): OrchestratorConfig(max_workers=0)
        with self.assertRaises(ValueError): OrchestratorConfig.from_dict({"bogus": 1})
    def test_config_from_env(self):
        cfg = OrchestratorConfig.from_env(environ={"AGENT_ORCH_MAX_WORKERS": "8",
                                                   "AGENT_ORCH_JITTER": "false"})
        self.assertEqual((cfg.max_workers, cfg.jitter), (8, False))
    def test_retry_uses_sleeper(self):
        calls, sleeps = {"n": 0}, []
        def flaky(task, memory):
            calls["n"] += 1
            if calls["n"] < 3: raise RuntimeError("boom")
            return "ok"
        g = TaskGraph([Task("t", "T", "w", retries=2)])
        orch = Orchestrator([Agent("w", flaky)],
                            retry_policy=RetryPolicy(base_seconds=0.01, jitter=False),
                            sleeper=sleeps.append)
        [r] = orch.run(g)
        self.assertTrue(r.ok); self.assertEqual(r.attempts, 3)
        self.assertEqual(sleeps, [0.01, 0.02])

class OrchestratorFeatureTests(unittest.TestCase):
    def test_parallel_levels(self):
        g = TaskGraph()
        g.add(Task("a", "A", "w")); g.add(Task("b", "B", "w"))
        g.add(Task("c", "C", "w", depends_on=["a", "b"]))
        results = Orchestrator([Agent("w", lambda t, m: t.id)]).run_parallel(g)
        self.assertTrue(all(r.ok for r in results))
        self.assertEqual([r.task_id for r in results], ["a", "b", "c"])
    def test_timeout(self):
        def slow(task, memory): time.sleep(0.3); return "late"
        g = TaskGraph([Task("t", "T", "w", timeout_seconds=0.05)])
        [r] = Orchestrator([Agent("w", slow)],
                           retry_policy=RetryPolicy.no_delay()).run(g)
        self.assertFalse(r.ok); self.assertIn("TimeoutError", r.error)
    def test_skipped_flag_and_trace_export(self):
        g = TaskGraph([Task("a", "A", "w"),
                       Task("b", "B", "w", depends_on=["a"])])
        def fail(task, memory): raise RuntimeError("no")
        orch = Orchestrator([Agent("w", fail)], retry_policy=RetryPolicy.no_delay())
        results = orch.run(g)
        self.assertTrue(results[1].skipped)
        trace = json.loads(orch.export_trace())
        self.assertTrue(any(e["event"] == "skipped" for e in trace["events"]))
    def test_tool_and_summarizer_agents(self):
        g = TaskGraph([
            Task("calc", "Calc", "tool",
                 payload={"tool": "calculator", "args": {"expression": "6*7"}}),
            Task("sum", "Sum", "summarizer",
                 payload={"text": "One. Two. Three. Four.", "max_sentences": 2},
                 depends_on=["calc"])])
        results = Orchestrator([ToolAgent(), SummarizerAgent()]).run(g)
        self.assertEqual(results[0].output, 42)
        self.assertEqual(results[1].output, "One. Two.")

class EvaluationTests(unittest.TestCase):
    def test_perfect_run_scores_100(self):
        from ai_agent_orchestrator.agents import CriticAgent, ExecutorAgent, PlannerAgent
        results = Orchestrator([PlannerAgent(), ExecutorAgent(), CriticAgent()]).run(
            build_demo("Demo goal"))
        report = evaluate_run(results, {"review": "approved"})
        self.assertEqual(report.score, 100.0); self.assertEqual(report.grade, "A")
        self.assertTrue(report.expectations_met)
    def test_failed_expectation_reported(self):
        from ai_agent_orchestrator import TaskResult
        report = evaluate_run([TaskResult("a", True, output=1)], {"a": 2})
        self.assertFalse(report.expectations_met)
        self.assertIn("expected 2", report.expectation_failures[0])

class ServerTests(unittest.TestCase):
    def test_health_and_tools(self):
        status, _, body = handle_request("GET", "/health")
        self.assertEqual(status, 200); self.assertIn('"ok"', body)
        status, _, body = handle_request("GET", "/tools")
        self.assertIn("calculator", body)
    def test_run_endpoint(self):
        status, _, body = handle_request(
            "POST", "/run", json.dumps({"goal": "Test goal"}).encode())
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(data["evaluation"]["grade"], "A")
    def test_bad_requests(self):
        self.assertEqual(handle_request("POST", "/run", b"not json")[0], 400)
        self.assertEqual(handle_request("POST", "/run", b"{}")[0], 400)
        self.assertEqual(handle_request("GET", "/missing")[0], 404)
        status, _, _ = handle_request("POST", "/tools/call",
            json.dumps({"tool": "calculator", "args": {"expression": "2+2"}}).encode())
        self.assertEqual(status, 200)

class CliTests(unittest.TestCase):
    def test_cli_tools_and_tool_call(self):
        self.assertEqual(main(["--tools"]), 0)
        self.assertEqual(main(["--tool", "slugify", "--tool-args", '{"text":"A B"}']), 0)
        self.assertEqual(main(["--tool", "nope"]), 2)
    def test_cli_evaluate_and_parallel(self):
        self.assertEqual(main(["Demo", "--evaluate", "--parallel"]), 0)

if __name__ == "__main__":
    unittest.main()
