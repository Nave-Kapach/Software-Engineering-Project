import random
import pytest
import importlib.util
from types import SimpleNamespace

from pathlib import Path
from fairtask.metrics import FAIR_S_DEFINITION, compute_metrics, validate_simulation_logs
from fairtask.model import PSProblem
from fairtask.simulator.simulator import EventSimulator, TaskLog
_gtw_path = Path(__file__).resolve().parents[1] / "src" / "fairtask" / "policies" / "gtw_policy.py"
_spec = importlib.util.spec_from_file_location("gtw_policy_mod", _gtw_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
GTWPolicy = _mod.GTWPolicy


def _sample_problem() -> PSProblem:
    return PSProblem(
        workers=("w1", "w2"),
        task_types=("A", "B"),
        arrival_rates={"A": 4.0, "B": 2.0},
        service_rates={("w1", "A"): 6.0, ("w1", "B"): 6.0, ("w2", "A"): 6.0},
        qualifications=frozenset({("w1", "A"), ("w1", "B"), ("w2", "A")}),
    )


def test_metrics_end_to_end_with_gtw():
    problem = _sample_problem()
    policy = GTWPolicy(problem, random.Random(42))
    sim = EventSimulator(problem, policy)
    arrivals = [
        (0.0, "req_1", "A"),
        (0.05, "req_2", "B"),
        (0.10, "req_3", "A"),
    ]
    sim.run(arrivals)
    metrics = compute_metrics(
        problem, sim, policy_name="GTW", total_arrivals=len(arrivals),
        measurement_horizon=0.10, runtime_seconds=0.01
    )
    assert metrics.is_valid
    assert metrics.completed_tasks == 3
    assert 0.0 <= metrics.fair_s <= 1.0
    assert metrics.fair_t >= 0.0
    assert metrics.fair_t == pytest.approx(metrics.fair_t_raw * 6.0)


def test_detects_unqualified_worker_violation():
    problem = _sample_problem()
    bad_logs = [
        TaskLog(
            task_id="bad_1",
            task_type="B",
            worker_id="w2",  # w2 is NOT qualified for B
            arrival_time=0.0,
            start_service_time=0.0,
            end_service_time=0.2,
        )
    ]
    errors = validate_simulation_logs(problem, bad_logs)
    assert len(errors) == 1
    assert "not qualified" in errors[0]


def test_empty_arrivals_handled_cleanly():
    problem = _sample_problem()
    sim = EventSimulator(problem, GTWPolicy(problem, random.Random(1)))
    sim.run([])
    metrics = compute_metrics(
        problem, sim, policy_name="GTW", total_arrivals=0, measurement_horizon=0.0
    )
    assert metrics.is_valid
    assert metrics.fair_s == 0.0
    assert metrics.fair_t == 0.0


def test_fair_t_normalizes_each_wait_by_its_assigned_worker_rate():
    problem = PSProblem(
        workers=("slow", "fast"),
        task_types=("A", "B"),
        arrival_rates={"A": 0.1, "B": 0.1},
        service_rates={("slow", "A"): 1.0, ("fast", "A"): 9.0,
                       ("slow", "B"): 2.0},
        qualifications=frozenset({("slow", "A"), ("fast", "A"), ("slow", "B")}),
    )
    logs = [
        TaskLog("a_slow", "A", "slow", 0.0, 1.0, 2.0),
        TaskLog("a_fast", "A", "fast", 0.0, 0.0, 1.0 / 9.0),
        TaskLog("b", "B", "slow", 1.5, 2.0, 2.5),
    ]
    sim = SimpleNamespace(
        completed_tasks_log=logs, clock=2.5,
        operator_states={"slow": SimpleNamespace(busy_time_total=1.5),
                         "fast": SimpleNamespace(busy_time_total=1.0 / 9.0)},
    )
    metrics = compute_metrics(
        problem, sim, policy_name="fixture", total_arrivals=3, measurement_horizon=2.5
    )

    assert metrics.is_valid
    # For A: mean(wait * assigned rate) = (1*1 + 0*9)/2 = 0.5,
    # whereas mean(wait) * mean(rate) = 0.5*5 = 2.5 (the old bug).
    assert metrics.relative_wait_by_type == pytest.approx({"A": 0.5, "B": 1.0})
    assert metrics.fair_t == pytest.approx(1.0)  # max over type means
    # Raw waiting statistics must remain in the original time unit.
    assert metrics.mean_wait_by_type == pytest.approx({"A": 0.5, "B": 0.5})
    assert metrics.fair_t_raw == pytest.approx(0.5)
    assert metrics.mean_wait_overall == pytest.approx(0.5)
    assert metrics.p95_wait_overall == pytest.approx(1.0)


@pytest.fixture
def window_problem():
    return PSProblem(
        workers=("w1", "w2"), task_types=("A",), arrival_rates={"A": 0.1},
        service_rates={("w1", "A"): 1.0, ("w2", "A"): 1.0},
        qualifications=frozenset({("w1", "A"), ("w2", "A")}),
    )


def _window_metrics(problem, logs, *, horizon, clock=20.0, total_arrivals=None):
    # Deliberately no operator_states: measurement must use completed intervals.
    sim = SimpleNamespace(completed_tasks_log=logs, clock=clock)
    return compute_metrics(
        problem, sim, policy_name="fixture",
        total_arrivals=len(logs) if total_arrivals is None else total_arrivals,
        measurement_horizon=horizon,
    )


@pytest.mark.parametrize("start,end,expected", [
    (2.0, 6.0, 0.4),       # entirely inside
    (8.0, 13.0, 0.2),      # crosses the end
    (12.0, 15.0, 0.0),     # begins after the window
    (-4.0, -1.0, 0.0),     # entirely before the window
    (-2.0, 3.0, 0.3),      # crosses the start
    (-2.0, 12.0, 1.0),     # covers the whole window
    (10.0, 12.0, 0.0),     # begins at the end boundary
    (-2.0, 0.0, 0.0),      # ends at the start boundary
    (5.0, 5.0, 0.0),       # zero-duration service
    (0.0, 10.0, 1.0),      # exact window
])
def test_fair_s_clips_service_to_measurement_window(window_problem, start, end, expected):
    logs = [TaskLog("task", "A", "w1", min(0.0, start), start, end)]
    metrics = _window_metrics(window_problem, logs, horizon=10.0)

    # The overlap formula is unchanged; negative log timestamps are now flagged.
    assert metrics.is_valid == (start >= 0.0 and end >= 0.0)
    if not metrics.is_valid:
        assert any("Negative" in error for error in metrics.validation_errors)
    assert metrics.worker_utilizations == pytest.approx({"w1": expected, "w2": 0.0})
    assert metrics.fair_s == pytest.approx(expected)


def test_fair_s_sums_multiple_services_for_one_operator(window_problem):
    logs = [
        TaskLog("first", "A", "w1", 0.0, 0.0, 2.0),
        TaskLog("second", "A", "w1", 3.0, 3.0, 5.0),
        TaskLog("crossing", "A", "w1", 8.0, 8.0, 12.0),
    ]
    metrics = _window_metrics(window_problem, list(reversed(logs)), horizon=10.0)

    assert metrics.is_valid
    assert metrics.worker_utilizations == pytest.approx({"w1": 0.6, "w2": 0.0})
    assert metrics.fair_s == pytest.approx(0.6)


@pytest.mark.parametrize("drain_end", [12.0, 30.0])
def test_fair_s_uses_common_window_despite_different_drain_times(window_problem, drain_end):
    logs = [TaskLog("crossing", "A", "w1", 8.0, 8.0, drain_end)]
    metrics = _window_metrics(window_problem, logs, horizon=10.0, clock=drain_end)

    assert metrics.is_valid
    assert metrics.fair_s == pytest.approx(0.2)
    assert metrics.total_time == drain_end
    assert metrics.measurement_start == 0.0
    assert metrics.measurement_end == metrics.measurement_duration == 10.0
    assert metrics.fair_s_definition == FAIR_S_DEFINITION


def test_fair_s_spread_and_jain_use_the_same_window_utilizations(window_problem):
    logs = [
        TaskLog("first", "A", "w1", 0.0, 0.0, 4.0),
        TaskLog("crossing", "A", "w1", 8.0, 8.0, 14.0),
        TaskLog("other", "A", "w2", 1.0, 1.0, 3.0),
    ]
    metrics = _window_metrics(window_problem, logs, horizon=10.0, clock=14.0)

    assert metrics.is_valid
    assert metrics.worker_utilizations == pytest.approx({"w1": 0.6, "w2": 0.2})
    assert metrics.fair_s == pytest.approx(0.6)
    assert metrics.utilization_spread == pytest.approx(0.4)
    assert metrics.jain_fairness_s == pytest.approx(0.8)


def test_measurement_window_can_extend_past_full_completion(window_problem):
    logs = [TaskLog("task", "A", "w1", 0.0, 0.0, 2.0)]
    metrics = _window_metrics(window_problem, logs, horizon=10.0, clock=2.0)

    assert metrics.is_valid
    assert metrics.total_time == 2.0
    assert metrics.measurement_duration == 10.0
    assert metrics.fair_s == pytest.approx(0.2)


@pytest.mark.parametrize("horizon", [0.0, 10.0])
def test_empty_window_metrics_are_explicit_and_finite(window_problem, horizon):
    metrics = _window_metrics(window_problem, [], horizon=horizon, clock=0.0)

    assert metrics.is_valid
    assert metrics.worker_utilizations == {"w1": 0.0, "w2": 0.0}
    assert metrics.fair_s == metrics.utilization_spread == metrics.fair_t == 0.0
    assert metrics.jain_fairness_s == 1.0
    assert metrics.total_time == 0.0
    assert metrics.measurement_start == 0.0
    assert metrics.measurement_end == metrics.measurement_duration == horizon


@pytest.mark.parametrize("horizon", [-1.0, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("nonempty", [False, True])
def test_invalid_horizons_are_rejected_even_for_empty_runs(window_problem, horizon, nonempty):
    logs = [TaskLog("task", "A", "w1", 0.0, 0.0, 1.0)] if nonempty else []
    with pytest.raises(ValueError, match="measurement_horizon must be finite and nonnegative"):
        _window_metrics(window_problem, logs, horizon=horizon)


@pytest.mark.parametrize("completed,total_arrivals", [(False, 1), (True, 1), (True, 0)])
def test_zero_horizon_rejected_for_completed_or_pending_arrivals(window_problem, completed, total_arrivals):
    logs = [TaskLog("task", "A", "w1", 0.0, 0.0, 1.0)] if completed else []
    with pytest.raises(ValueError, match="measurement_horizon must be positive"):
        _window_metrics(window_problem, logs, horizon=0.0, total_arrivals=total_arrivals)


def test_measurement_horizon_is_required(window_problem):
    with pytest.raises(TypeError, match="measurement_horizon"):
        compute_metrics(
            window_problem, SimpleNamespace(completed_tasks_log=[], clock=0.0),
            policy_name="fixture", total_arrivals=0,
        )


def test_adjacent_services_fill_window_without_utilization_above_one(window_problem):
    logs = [
        TaskLog(str(i), "A", "w1", i / 10, i / 10, (i + 1) / 10)
        for i in range(100)
    ]
    metrics = _window_metrics(window_problem, logs, horizon=10.0, clock=10.0)

    assert metrics.is_valid
    assert metrics.worker_utilizations["w1"] == pytest.approx(1.0)
    assert all(0.0 <= u <= 1.0 + 1e-9 for u in metrics.worker_utilizations.values())


def test_excess_utilization_is_reported_instead_of_silently_clamped(window_problem):
    logs = [
        TaskLog("first", "A", "w1", 0.0, 0.0, 8.0),
        TaskLog("overlapping", "A", "w1", 2.0, 2.0, 10.0),
    ]
    metrics = _window_metrics(window_problem, logs, horizon=10.0)

    assert not metrics.is_valid
    assert metrics.worker_utilizations["w1"] == pytest.approx(1.6)
    assert any("utilization exceeds 1" in error for error in metrics.validation_errors)


def test_measurement_window_does_not_change_fair_t_or_completion_validation(window_problem):
    logs = [TaskLog("late", "A", "w1", 1.0, 12.0, 15.0)]
    narrow = _window_metrics(window_problem, logs, horizon=10.0, total_arrivals=2)
    wide = _window_metrics(window_problem, logs, horizon=20.0, total_arrivals=2)

    assert narrow.fair_s == 0.0
    assert wide.fair_s == pytest.approx(3.0 / 20.0)
    assert narrow.fair_t == wide.fair_t == 11.0
    assert narrow.mean_wait_by_type == wide.mean_wait_by_type == {"A": 11.0}
    assert not narrow.is_valid and not wide.is_valid
    assert narrow.uncompleted_tasks == wide.uncompleted_tasks == 1
