"""Run evaluation: score a finished run instead of eyeballing logs."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable
from .agent import TaskResult


@dataclass
class EvaluationReport:
    total: int
    succeeded: int
    failed: int
    skipped: int
    success_rate: float          # succeeded / total, 0..1
    score: float                 # 0..100, penalises retries and skips
    grade: str                   # A..F from score
    total_attempts: int
    retried_tasks: list[str] = field(default_factory=list)
    slowest_task: str | None = None
    slowest_ms: float = 0.0
    total_duration_ms: float = 0.0
    expectations_met: bool | None = None
    expectation_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        return (f"{self.succeeded}/{self.total} ok, {self.failed} failed, "
                f"{self.skipped} skipped; score {self.score:.1f}/100 (grade {self.grade})")


def _grade(score: float) -> str:
    for cut, grade in ((90, "A"), (75, "B"), (60, "C"), (40, "D")):
        if score >= cut:
            return grade
    return "F"


def evaluate_run(results: Iterable[TaskResult],
                 expected_outputs: dict[str, Any] | None = None) -> EvaluationReport:
    """Score ``results``.

    Score = 100 * success_rate, minus 2 points per retry attempt beyond
    the first (capped at 20) and 5 per skipped task (capped at 25).
    ``expected_outputs`` maps task_id -> expected output (exact match, or
    a callable predicate receiving the actual output).
    """
    results = list(results)
    total = len(results)
    succeeded = sum(1 for r in results if r.ok)
    skipped = sum(1 for r in results if r.skipped)
    failed = total - succeeded - skipped
    rate = succeeded / total if total else 0.0
    extra_attempts = sum(max(0, r.attempts - 1) for r in results)
    score = max(0.0, 100 * rate - min(20, 2 * extra_attempts) - min(25, 5 * skipped))
    slowest = max(results, key=lambda r: r.duration_ms, default=None)

    failures: list[str] = []
    if expected_outputs:
        by_id = {r.task_id: r for r in results}
        for task_id, expected in expected_outputs.items():
            result = by_id.get(task_id)
            if result is None:
                failures.append(f"{task_id}: no result")
            elif not result.ok:
                failures.append(f"{task_id}: not ok ({result.error})")
            elif callable(expected):
                try:
                    passed = expected(result.output)
                except Exception as exc:
                    failures.append(f"{task_id}: predicate raised {type(exc).__name__}: {exc}")
                else:
                    if not passed:
                        failures.append(f"{task_id}: predicate failed for {result.output!r}")
            elif result.output != expected:
                failures.append(f"{task_id}: expected {expected!r}, got {result.output!r}")

    return EvaluationReport(
        total=total, succeeded=succeeded, failed=failed, skipped=skipped,
        success_rate=round(rate, 4), score=round(score, 2), grade=_grade(score),
        total_attempts=sum(r.attempts for r in results),
        retried_tasks=[r.task_id for r in results if r.attempts > 1],
        slowest_task=slowest.task_id if slowest else None,
        slowest_ms=round(slowest.duration_ms, 3) if slowest else 0.0,
        total_duration_ms=round(sum(r.duration_ms for r in results), 3),
        expectations_met=(not failures) if expected_outputs else None,
        expectation_failures=failures,
    )
