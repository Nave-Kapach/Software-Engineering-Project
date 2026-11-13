"""Arrival validation and full-drain integrity; scheduling order is out of scope."""

from collections import Counter
import random
from unittest.mock import Mock

import numpy as np
import pytest

from fairtask import SimFPSPolicy, solve_ps
from fairtask.experiments import GTWPolicy, GWUPolicy
from fairtask.model import PSProblem
from fairtask.simulator.simulator import EventSimulator


@pytest.fixture
def problem():
    return PSProblem(
        workers=("w1", "w2"), task_types=("A", "B"),
        arrival_rates={"A": 0.1, "B": 0.1},
        service_rates={("w1", "A"): 1.0, ("w2", "B"): 2.0},
        qualifications=frozenset({("w1", "A"), ("w2", "B")}),
    )


@pytest.fixture
def simulator(problem):
    # A spy makes pre-run rejection independent of policy-side validation.
    choose_worker = Mock(side_effect=lambda request, context: "w2" if request.task_type == "B" else "w1")
    return EventSimulator(problem, Mock(choose_worker=choose_worker))


def assert_rejected_before_execution(simulator, arrivals, monkeypatch):
    sample = Mock(return_value=2.0)
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", sample)

    with pytest.raises(ValueError):
        simulator.run(arrivals)

    simulator.policy.choose_worker.assert_not_called()
    sample.assert_not_called()
    assert simulator.clock == 0.0
    assert simulator.events == []
    assert simulator.completed_tasks_log == []
    for state in simulator.operator_states.values():
        assert state.is_free
        assert state.queue == []
        assert state.current_task is None
        assert state.busy_time_total == 0.0


@pytest.mark.parametrize("timestamp", [
    -1.0, float("nan"), float("inf"), -float("inf"),
    "1.0", None, True, False, complex(1, 0), [],
])
def test_invalid_arrival_time_rejected_atomically(simulator, monkeypatch, timestamp):
    assert_rejected_before_execution(
        simulator, [(0.0, "valid", "A"), (timestamp, "invalid", "A")], monkeypatch,
    )


def test_duplicate_arrival_ids_rejected_before_execution(simulator, monkeypatch):
    # Different times and types do not make a reused request ID unique.
    assert_rejected_before_execution(
        simulator, [(0.0, "same", "A"), (1.0, "same", "B")], monkeypatch,
    )


@pytest.mark.parametrize("record", [None, (), (1.0, "id"), (1.0, "id", "A", "extra"), "0xA"])
def test_malformed_arrival_record_rejected_atomically(simulator, monkeypatch, record):
    assert_rejected_before_execution(simulator, [(0.0, "valid", "A"), record], monkeypatch)


@pytest.mark.parametrize("task_id", [None, "", "   ", 1, []])
def test_invalid_request_id_rejected_atomically(simulator, monkeypatch, task_id):
    assert_rejected_before_execution(
        simulator, [(0.0, "valid", "A"), (1.0, task_id, "A")], monkeypatch,
    )


@pytest.mark.parametrize("task_type", [None, "", "unknown", []])
def test_invalid_task_type_rejected_atomically(simulator, monkeypatch, task_type):
    assert_rejected_before_execution(
        simulator, [(0.0, "valid", "A"), (1.0, "invalid", task_type)], monkeypatch,
    )


@pytest.mark.parametrize("policy_name", ["SIM-F(PS)", "GTW", "GWU"])
@pytest.mark.parametrize("arrivals", [
    [],
    [(0, "only", "A")],
    [(0.0, f"same-time-{i}", "A") for i in range(4)],
    [(5.0, "late", "A"), (0.0, "early", "A"), (1.0, "middle", "A")],
    [(0.0, "a1", "A"), (0.0, "b1", "B"),
     (0.5, "a2", "A"), (0.5, "b2", "B"),
     (1.0, "a3", "A"), (1.0, "b3", "B")],
    [(100.0, "after-long-idle", "B")],
])
def test_valid_workload_has_exact_completions_and_drained_state(
    problem, monkeypatch, policy_name, arrivals,
):
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", lambda rate: 2.0)
    if policy_name == "SIM-F(PS)":
        policy = SimFPSPolicy(problem, solve_ps(problem), np.random.default_rng(42))
    elif policy_name == "GTW":
        policy = GTWPolicy(problem, random.Random(42))
    else:
        policy = GWUPolicy(problem, random.Random(42))
    sim = EventSimulator(problem, policy)

    assert sim.run(arrivals) is None  # Existing API has no result object.

    expected = {task_id: (arrival_time, task_type) for arrival_time, task_id, task_type in arrivals}
    assert Counter(log.task_id for log in sim.completed_tasks_log) == Counter(expected.keys())
    for log in sim.completed_tasks_log:
        assert (log.arrival_time, log.task_type) == expected[log.task_id]
        assert (log.worker_id, log.task_type) in problem.qualifications
        assert log.arrival_time <= log.start_service_time <= log.end_service_time
    assert sim.events == []
    assert sim.clock == max((log.end_service_time for log in sim.completed_tasks_log), default=0.0)
    for worker_id, state in sim.operator_states.items():
        assert state.queue == []
        assert state.current_task is None
        assert state.is_free
        assert state.busy_time_total == pytest.approx(sum(
            log.end_service_time - log.start_service_time
            for log in sim.completed_tasks_log if log.worker_id == worker_id
        ))


def test_list_records_and_integer_times_remain_supported(simulator, monkeypatch):
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", lambda rate: 2.0)
    sim = simulator
    sim.run([[1, "later", "A"], [0, "earlier", "A"]])
    assert {log.task_id for log in sim.completed_tasks_log} == {"earlier", "later"}
    assert sim.clock == 4.0
