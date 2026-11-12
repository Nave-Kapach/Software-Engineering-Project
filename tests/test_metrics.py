import random
import pytest
import importlib.util

from pathlib import Path
from fairtask.metrics import compute_metrics, validate_simulation_logs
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
        problem, sim, policy_name="GTW", total_arrivals=len(arrivals), runtime_seconds=0.01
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
    metrics = compute_metrics(problem, sim, policy_name="GTW", total_arrivals=0)
    assert metrics.is_valid
    assert metrics.fair_s == 0.0
    assert metrics.fair_t == 0.0