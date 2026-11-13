"""Completed-log validation regressions, independent of simulator scheduling."""

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from fairtask.metrics import compute_metrics, validate_simulation_logs
from fairtask.model import PSProblem
from fairtask.simulator.simulator import TaskLog


@pytest.fixture
def problem():
    rates = {("w1", "A"): 1.0, ("w1", "B"): 1.0, ("w2", "A"): 1.0}
    return PSProblem(
        workers=("w1", "w2"), task_types=("A", "B"),
        arrival_rates={"A": 0.1, "B": 0.1}, service_rates=rates,
        qualifications=frozenset(rates),
    )


def _metrics(problem, logs, *, total_arrivals=None, clock=20.0, horizon=10.0):
    return compute_metrics(
        problem, SimpleNamespace(completed_tasks_log=logs, clock=clock),
        policy_name="validation-fixture",
        total_arrivals=len(logs) if total_arrivals is None else total_arrivals,
        measurement_horizon=horizon,
    )


def _assert_invalid(metrics, diagnostic):
    assert not metrics.is_valid
    assert any(diagnostic in error for error in metrics.validation_errors)


def _assert_undefined_metrics(metrics):
    values = [
        metrics.fair_s, metrics.utilization_spread, metrics.jain_fairness_s,
        metrics.fair_t, metrics.fair_t_raw, metrics.mean_wait_overall,
        metrics.p95_wait_overall, *metrics.worker_utilizations.values(),
        *metrics.mean_wait_by_type.values(), *metrics.relative_wait_by_type.values(),
    ]
    assert all(math.isnan(value) for value in values)


@pytest.mark.parametrize("intervals,expected_utilization", [
    ([(1.0, 3.0), (2.0, 4.0)], 0.4),       # overlap despite utilization below 1
    ([(11.0, 13.0), (12.0, 14.0)], 0.0),   # entirely after H
    ([(1.0, 5.0), (2.0, 3.0), (4.0, 6.0)], 0.7),  # nested interval
])
def test_full_timeline_overlaps_are_detected(problem, intervals, expected_utilization):
    logs = [TaskLog(str(i), "A", "w1", 0.0, start, end)
            for i, (start, end) in enumerate(intervals)]
    logs.reverse()  # validation must not depend on log ordering
    metrics = _metrics(problem, logs)

    _assert_invalid(metrics, "Overlapping service intervals")
    assert metrics.worker_utilizations["w1"] == pytest.approx(expected_utilization)
    errors = validate_simulation_logs(problem, logs)
    assert any("Overlapping service intervals" in error for error in errors)
    if len(intervals) == 3:
        assert sum("Overlapping" in error for error in errors) == 2


def test_adjacent_services_and_zero_duration_service_are_accepted(problem):
    logs = [
        TaskLog("a", "A", "w1", 0.0, 0.0, 2.0),
        TaskLog("b", "A", "w1", 0.0, 2.0, 4.0),
        TaskLog("instant", "A", "w1", 0.0, 3.0, 3.0),
    ]
    assert validate_simulation_logs(problem, list(reversed(logs))) == ()
    assert _metrics(problem, logs).is_valid


def test_simultaneous_services_on_different_workers_are_accepted(problem):
    logs = [
        TaskLog("a", "A", "w1", 0.0, 1.0, 4.0),
        TaskLog("b", "A", "w2", 0.0, 1.0, 4.0),
    ]
    assert _metrics(problem, logs).is_valid


@pytest.mark.parametrize("offset,valid", [(0.0, True), (-5e-13, True), (-2e-12, False)])
def test_overlap_tolerance_is_absolute_and_small(problem, offset, valid):
    logs = [
        TaskLog("a", "A", "w1", 0.0, 0.0, 2.0),
        TaskLog("b", "A", "w1", 0.0, 2.0 + offset, 3.0),
    ]
    metrics = _metrics(problem, logs)
    assert metrics.is_valid is valid
    if not valid:
        _assert_invalid(metrics, "Overlapping")


@pytest.mark.parametrize("field", ["arrival_time", "start_service_time", "end_service_time"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), None, "1", True])
def test_nonfinite_or_malformed_timestamps_are_flagged_before_calculation(problem, field, value):
    log = replace(TaskLog("a", "A", "w1", 0.0, 1.0, 2.0), **{field: value})
    metrics = _metrics(problem, [log])

    _assert_invalid(metrics, f"{field} must be a finite number")
    _assert_undefined_metrics(metrics)
    assert any(field in error for error in validate_simulation_logs(problem, [log]))
    assert metrics.completed_tasks == 1
    assert metrics.total_time == 20.0
    assert metrics.measurement_end == metrics.measurement_duration == 10.0
    assert getattr(log, field) is value  # invalid data is not repaired


@pytest.mark.parametrize("field", ["arrival_time", "start_service_time", "end_service_time"])
@pytest.mark.parametrize("value", [-1.0, -1e-15])
def test_negative_timestamps_are_flagged_without_a_zero_tolerance_exception(problem, field, value):
    log = replace(TaskLog("a", "A", "w1", 0.0, 1.0, 2.0), **{field: value})
    metrics = _metrics(problem, [log])

    _assert_invalid(metrics, f"Negative {field}")
    assert getattr(log, field) == value


@pytest.mark.parametrize("arrival,start,end,diagnostic", [
    (2.0, 1.0, 3.0, "Causality violation"),
    (0.0, 3.0, 2.0, "Duration violation"),
])
def test_invalid_timestamp_order_is_flagged(problem, arrival, start, end, diagnostic):
    log = TaskLog("a", "A", "w1", arrival, start, end)
    _assert_invalid(_metrics(problem, [log]), diagnostic)


@pytest.mark.parametrize("clock", [float("nan"), float("inf"), -float("inf"), -1.0, None, "2", True])
@pytest.mark.parametrize("nonempty", [False, True])
def test_invalid_simulation_clock_is_flagged_even_without_completions(problem, clock, nonempty):
    logs = [TaskLog("a", "A", "w1", 0.0, 1.0, 2.0)] if nonempty else []
    _assert_invalid(_metrics(problem, logs, clock=clock), "Simulation clock")


@pytest.mark.parametrize("offset,valid", [(0.0, True), (-5e-13, True), (-2e-12, False), (-1.0, False)])
def test_final_clock_cannot_precede_latest_completion(problem, offset, valid):
    logs = [
        TaskLog("latest", "A", "w2", 0.0, 3.0, 5.0),
        TaskLog("earlier", "A", "w1", 0.0, 1.0, 2.0),
    ]
    metrics = _metrics(problem, logs, clock=5.0 + offset)
    assert metrics.is_valid is valid
    assert metrics.total_time == 5.0 + offset
    if not valid:
        _assert_invalid(metrics, "earlier than the latest completion")


@pytest.mark.parametrize("field,value,diagnostic", [
    ("worker_id", "unknown", "worker ID"),
    ("worker_id", "", "worker ID"),
    ("worker_id", None, "worker ID"),
    ("worker_id", [], "worker ID"),
    ("task_type", "unknown", "task type"),
    ("task_type", "", "task type"),
    ("task_type", None, "task type"),
    ("task_type", [], "task type"),
])
def test_invalid_assignment_keys_return_diagnostics_instead_of_key_errors(problem, field, value, diagnostic):
    log = replace(TaskLog("a", "A", "w1", 0.0, 1.0, 2.0), **{field: value})
    metrics = _metrics(problem, [log])

    _assert_invalid(metrics, diagnostic)
    _assert_undefined_metrics(metrics)
    assert any(diagnostic in error for error in validate_simulation_logs(problem, [log]))


def test_unqualified_assignment_never_looks_up_a_missing_service_rate(problem):
    log = TaskLog("a", "B", "w2", 0.0, 1.0, 2.0)
    metrics = _metrics(problem, [log])

    _assert_invalid(metrics, "not qualified")
    _assert_undefined_metrics(metrics)


@pytest.mark.parametrize("task_id", ["", "  ", None, [], False])
def test_empty_or_malformed_task_ids_are_flagged(problem, task_id):
    log = TaskLog(task_id, "A", "w1", 0.0, 1.0, 2.0)
    _assert_invalid(_metrics(problem, [log]), "Task ID must be a nonempty string")


def test_duplicate_task_ids_are_flagged_across_workers(problem):
    logs = [
        TaskLog("same", "A", "w1", 0.0, 1.0, 2.0),
        TaskLog("same", "A", "w2", 0.0, 1.0, 2.0),
    ]
    _assert_invalid(_metrics(problem, logs), "Duplicate task completion")


@pytest.mark.parametrize("completed,arrivals,diagnostic", [
    (2, 1, "Excess completions"), (1, 0, "Excess completions"),
    (1, 2, "Incomplete run"), (0, 1, "Incomplete run"),
])
def test_completion_count_mismatch_is_never_reported_as_valid(problem, completed, arrivals, diagnostic):
    logs = [TaskLog(str(i), "A", "w1", 0.0, float(i), float(i + 1))
            for i in range(completed)]
    metrics = _metrics(problem, logs, total_arrivals=arrivals)

    _assert_invalid(metrics, diagnostic)
    assert metrics.completed_tasks == completed
    assert metrics.uncompleted_tasks == arrivals - completed


@pytest.mark.parametrize("arrivals", [-1, 1.5, float("nan"), float("inf"), True, "1"])
def test_malformed_arrival_count_is_explicitly_rejected(problem, arrivals):
    with pytest.raises(ValueError, match="total_arrivals must be a nonnegative integer"):
        _metrics(problem, [], total_arrivals=arrivals, clock=0.0)


def test_multiple_validation_errors_are_collected_before_unsafe_calculations(problem):
    logs = [TaskLog("", "unknown-type", "unknown-worker", float("nan"), 1.0, 2.0)]
    metrics = _metrics(problem, logs, total_arrivals=0, clock=1.0)

    for diagnostic in ("Task ID", "worker ID", "task type", "arrival_time", "Excess completions", "latest completion"):
        _assert_invalid(metrics, diagnostic)
    _assert_undefined_metrics(metrics)
