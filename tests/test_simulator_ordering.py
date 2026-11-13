"""Lock down existing per-worker FIFO and event ties without changing routing."""

from collections import Counter
import heapq
from itertools import permutations
import random
from unittest.mock import Mock

import numpy as np
import pytest

from fairtask import SimFPSPolicy, solve_ps
from fairtask.experiments import GTWPolicy, GWUPolicy
from fairtask.model import PSProblem
from fairtask.simulator.simulator import ArrivalEvent, CompletionEvent, EventSimulator


class TracedSimulator(EventSimulator):
    """Observe real handlers and service starts; delegate all execution unchanged."""

    def __init__(self, problem, policy):
        super().__init__(problem, policy)
        self.trace = []
        self.starts = []

    def _handle_arrival(self, event):
        self.trace.append((self.clock, "arrival", event.task_id))
        super()._handle_arrival(event)

    def _handle_completion(self, event):
        self.trace.append((self.clock, "completion", event.task_id))
        super()._handle_completion(event)

    def _start_service(self, worker_id):
        self.starts.append((self.clock, worker_id, self.operator_states[worker_id].queue[0].request_id))
        super()._start_service(worker_id)


class ObservedPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.calls = []

    def choose_worker(self, request, context):
        worker_id = self.policy.choose_worker(request, context)
        self.calls.append((request.request_id, context, worker_id))
        return worker_id


@pytest.fixture(params=["SIM-F(PS)", "GTW", "GWU"])
def policy_name(request):
    return request.param


@pytest.fixture
def single_worker():
    return PSProblem(
        workers=("w",), task_types=("A", "B"),
        arrival_rates={"A": 0.1, "B": 0.1},
        service_rates={("w", "A"): 1.0, ("w", "B"): 1.0},
        qualifications=frozenset({("w", "A"), ("w", "B")}),
    )


@pytest.fixture
def two_workers():
    # Worker order, request order and lexical completion order deliberately differ.
    edges = frozenset({("w-z", "Z"), ("w-a", "A"),
                       ("w-z", "shared"), ("w-a", "shared")})
    return PSProblem(
        workers=("w-z", "w-a"), task_types=("Z", "A", "shared"),
        arrival_rates={"Z": 0.1, "A": 0.1, "shared": 0.1},
        service_rates={edge: 1.0 for edge in edges}, qualifications=edges,
    )


def run_case(monkeypatch, problem, policy_name, arrivals, durations=None):
    sample = Mock(return_value=2.0) if durations is None else Mock(side_effect=durations)
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", sample)
    if policy_name == "SIM-F(PS)":
        policy = SimFPSPolicy(problem, solve_ps(problem), np.random.default_rng(42))
    elif policy_name == "GTW":
        policy = GTWPolicy(problem, random.Random(42))
    else:
        policy = GWUPolicy(problem, random.Random(42))
    observed = ObservedPolicy(policy)
    sim = TracedSimulator(problem, observed)
    sim.run(arrivals)

    expected = {task_id: (time, task_type) for time, task_id, task_type in arrivals}
    assert Counter(log.task_id for log in sim.completed_tasks_log) == Counter(expected.keys())
    assert Counter(task_id for _, _, task_id in sim.starts) == Counter(expected.keys())
    assert sample.call_count == len(arrivals)
    assert len(observed.calls) == len(arrivals)  # Dequeueing never reroutes a request.
    assert Counter(task_id for _, kind, task_id in sim.trace if kind == "arrival") == Counter(expected.keys())
    assert Counter(task_id for _, kind, task_id in sim.trace if kind == "completion") == Counter(expected.keys())
    assert [time for time, _, _ in sim.trace] == sorted(time for time, _, _ in sim.trace)
    for log in sim.completed_tasks_log:
        assert (log.arrival_time, log.task_type) == expected[log.task_id]
        assert (log.worker_id, log.task_type) in problem.qualifications
        assert log.arrival_time <= log.start_service_time <= log.end_service_time
    for worker_id, state in sim.operator_states.items():
        logs = sorted(
            (log for log in sim.completed_tasks_log if log.worker_id == worker_id),
            key=lambda log: (log.start_service_time, log.end_service_time),
        )
        assert all(left.end_service_time <= right.start_service_time for left, right in zip(logs, logs[1:]))
        assert state.busy_time_total == pytest.approx(sum(
            log.end_service_time - log.start_service_time for log in logs
        ))
        assert state.is_free and state.current_task is None and state.queue == []
    assert sim.events == []
    assert sim.clock == max(log.end_service_time for log in sim.completed_tasks_log)
    return sim, observed


@pytest.mark.parametrize("ids", [
    ("z-active", "y-first", "b-second", "a-last"),
    ("a-active", "b-first", "y-second", "z-last"),
])
def test_fifo_uses_arrival_order_across_types_and_ids(
    monkeypatch, single_worker, policy_name, ids,
):
    active, first, second, last = ids
    # Input order is reversed; all later requests wait behind the active service.
    arrivals = [(0.75, last, "B"), (0.5, second, "A"),
                (0.25, first, "B"), (0.0, active, "A")]
    sim, _ = run_case(monkeypatch, single_worker, policy_name, arrivals)
    assert sim.starts == [(0.0, "w", active), (2.0, "w", first),
                          (4.0, "w", second), (6.0, "w", last)]


@pytest.mark.parametrize("order", list(permutations(("z", "a", "m"))))
def test_simultaneous_arrivals_enter_fifo_in_request_id_order(
    monkeypatch, single_worker, policy_name, order,
):
    types = {"z": "A", "a": "B", "m": "A"}
    arrivals = [(0.0, "active", "A")] + [(1.0, task_id, types[task_id]) for task_id in order]
    sim, _ = run_case(monkeypatch, single_worker, policy_name, arrivals)
    assert [task_id for _, _, task_id in sim.starts] == ["active", "a", "m", "z"]
    assert [task_id for time, kind, task_id in sim.trace if time == 1.0 and kind == "arrival"] == ["a", "m", "z"]


def test_queued_task_starts_before_arrival_at_completion_time(
    monkeypatch, single_worker, policy_name,
):
    arrivals = [(2.0, "a-new", "A"), (1.0, "z-waiting", "B"), (0.0, "active", "A")]
    sim, observed = run_case(monkeypatch, single_worker, policy_name, arrivals)
    assert sim.starts == [(0.0, "w", "active"), (2.0, "w", "z-waiting"), (4.0, "w", "a-new")]
    assert [entry for entry in sim.trace if entry[0] == 2.0] == [
        (2.0, "completion", "active"), (2.0, "arrival", "a-new"),
    ]
    _, context, _ = next(call for call in observed.calls if call[0] == "a-new")
    worker = context.operators[0]
    assert not worker.is_free
    assert worker.current_task_type == "B" and worker.elapsed_service == 0.0
    assert worker.queued_task_types == () and worker.busy_time == 2.0


@pytest.mark.parametrize("reverse_input", [False, True])
def test_all_simultaneous_completions_precede_new_arrivals(
    monkeypatch, two_workers, policy_name, reverse_input,
):
    arrivals = [(0.0, "a-start-Z", "Z"), (0.0, "z-start-A", "A"),
                (2.0, "z-new", "shared"), (2.0, "a-new", "shared")]
    if reverse_input:
        arrivals.reverse()
    sim, observed = run_case(monkeypatch, two_workers, policy_name, arrivals)
    assert [entry for entry in sim.trace if entry[0] == 2.0] == [
        (2.0, "completion", "z-start-A"),  # w-a, despite its larger request ID
        (2.0, "completion", "a-start-Z"),  # w-z
        (2.0, "arrival", "a-new"), (2.0, "arrival", "z-new"),
    ]
    _, first_context, first_chosen = next(call for call in observed.calls if call[0] == "a-new")
    assert all(op.is_free and op.current_task_type is None for op in first_context.operators)
    assert all(op.busy_time == 2.0 for op in first_context.operators)
    _, second_context, _ = next(call for call in observed.calls if call[0] == "z-new")
    chosen_snapshot = next(op for op in second_context.operators if op.worker_id == first_chosen)
    assert not chosen_snapshot.is_free and chosen_snapshot.current_task_type == "shared"


def test_simultaneous_completions_restart_existing_worker_queues(
    monkeypatch, two_workers, policy_name,
):
    arrivals = [(0.0, "a-start-Z", "Z"), (0.0, "z-start-A", "A"),
                (1.0, "q-Z", "Z"), (1.0, "q-A", "A"), (2.0, "new", "shared")]
    sim, observed = run_case(monkeypatch, two_workers, policy_name, arrivals)
    assert [entry for entry in sim.trace if entry[0] == 2.0] == [
        (2.0, "completion", "z-start-A"), (2.0, "completion", "a-start-Z"),
        (2.0, "arrival", "new"),
    ]
    assert [start for start in sim.starts if start[0] == 2.0] == [
        (2.0, "w-a", "q-A"), (2.0, "w-z", "q-Z"),
    ]
    _, context, _ = next(call for call in observed.calls if call[0] == "new")
    assert all(not op.is_free and op.elapsed_service == 0.0 for op in context.operators)
    assert {op.worker_id: op.current_task_type for op in context.operators} == {"w-a": "A", "w-z": "Z"}
    assert all(op.queued_task_types == () for op in context.operators)
    new_log = next(log for log in sim.completed_tasks_log if log.task_id == "new")
    assert new_log.start_service_time == 4.0


def test_new_zero_duration_completions_precede_pending_arrivals(
    monkeypatch, single_worker, policy_name,
):
    arrivals = [(0.0, "active", "A"), (1.0, "waiting", "B"),
                (2.0, "z-new", "B"), (2.0, "a-new", "A")]
    sim, _ = run_case(monkeypatch, single_worker, policy_name, arrivals, durations=[2.0, 0.0, 0.0, 1.0])
    assert [entry for entry in sim.trace if entry[0] == 2.0] == [
        (2.0, "completion", "active"), (2.0, "completion", "waiting"),
        (2.0, "arrival", "a-new"), (2.0, "completion", "a-new"),
        (2.0, "arrival", "z-new"),
    ]
    assert sim.clock == 3.0


def test_heap_priority_is_independent_of_event_insertion_order():
    # Also cover the completion task-ID fallback directly, without executing an
    # invalid workload containing two active tasks on the same worker.
    expected = [
        ArrivalEvent(0.0, "early", "A"),
        CompletionEvent(1.0, "w-a", "a"),
        CompletionEvent(1.0, "w-a", "z"),
        CompletionEvent(1.0, "w-z", "a"),
        ArrivalEvent(1.0, "a", "A"),
        ArrivalEvent(1.0, "z", "A"),
    ]
    for insertion_order in permutations(expected):
        events = []
        for event in insertion_order:
            heapq.heappush(events, event)
        assert [heapq.heappop(events) for _ in expected] == expected
