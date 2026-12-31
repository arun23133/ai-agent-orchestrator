"""Regression tests from the QA audit (agency sign-off pass)."""
import json, time, unittest
from ai_agent_orchestrator import (Agent, Orchestrator, OrchestratorConfig,
                                   SQLiteMemory, Task, TaskGraph, evaluate_run)
from ai_agent_orchestrator.agent import TaskResult
from ai_agent_orchestrator.server import handle_request
from ai_agent_orchestrator.tools import ToolError, calculator, default_registry

class TimeoutTests(unittest.TestCase):
    def test_timeout_returns_promptly(self):
        def slow(task, memory):
            time.sleep(2); return "late"
        graph = TaskGraph([Task("a", "A", "w", timeout_seconds=0.05)])
        started = time.time()
        [result] = Orchestrator([Agent("w", slow)]).run(graph)
        self.assertLess(time.time() - started, 1.0)
        self.assertIn("TimeoutError", result.error)

class CalculatorTests(unittest.TestCase):
    def test_division_by_zero_is_tool_error(self):
        with self.assertRaises(ToolError): calculator("1/0")
    def test_huge_exponent_rejected_fast(self):
        started = time.time()
        with self.assertRaises(ToolError): calculator("9**9**9")
        self.assertLess(time.time() - started, 1.0)
    def test_complex_result_rejected(self):
        with self.assertRaises(ToolError): calculator("(-1)**0.5")
    def test_bool_constant_rejected(self):
        with self.assertRaises(ToolError): calculator("True+1")
    def test_server_calc_error_is_400_not_crash(self):
        status, _, body = handle_request(
            "POST", "/tools/call",
            json.dumps({"tool": "calculator", "args": {"expression": "1/0"}}).encode())
        self.assertEqual(status, 400)

class ValidationTests(unittest.TestCase):
    def test_task_depends_on_string_rejected(self):
        with self.assertRaises(ValueError): Task("a", "A", "w", depends_on="fetch")
    def test_task_retries_bool_rejected(self):
        with self.assertRaises(ValueError): Task("a", "A", "w", retries=True)
    def test_config_types(self):
        with self.assertRaises(ValueError): OrchestratorConfig(max_workers="4")
        with self.assertRaises(ValueError): OrchestratorConfig(jitter="false")
        with self.assertRaises(ValueError):
            OrchestratorConfig.from_env(environ={"AGENT_ORCH_JITTER": "maybe"})
    def test_agent_dict_key_mismatch(self):
        with self.assertRaises(ValueError):
            Orchestrator({"other": Agent("w", lambda t, m: 1)})
    def test_skipped_ok_result_rejected(self):
        with self.assertRaises(ValueError): TaskResult("a", ok=True, skipped=True)
    def test_predicate_exception_reported(self):
        report = evaluate_run([TaskResult("a", ok=True, output=1)],
                              {"a": lambda v: 1 / 0})
        self.assertFalse(report.expectations_met)
        self.assertIn("predicate raised", report.expectation_failures[0])
    def test_memory_write_failure_not_retried(self):
        calls = []
        def agent(task, memory):
            calls.append(1); return object()  # not JSON-serialisable
        graph = TaskGraph([Task("a", "A", "w", retries=3)])
        with SQLiteMemory(":memory:") as memory:
            [result] = Orchestrator([Agent("w", agent)], memory=memory).run(graph)
        self.assertFalse(result.ok)
        self.assertEqual(len(calls), 1)
        self.assertIn("memory write failed", result.error)
    def test_server_goal_type(self):
        status, _, _ = handle_request("POST", "/run", b'{"goal": 123}')
        self.assertEqual(status, 400)

if __name__ == "__main__":
    unittest.main()
