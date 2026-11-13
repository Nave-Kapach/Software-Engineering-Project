"""GTW waiting-estimate regressions for paper section 4.1."""

from dataclasses import replace
import random

import pytest

from fairtask.experiments import GTWPolicy
from fairtask.interfaces import AllocationContext, AllocationRequest, OperatorSnapshot
from fairtask.model import PSProblem


@pytest.fixture
def problem():
    rates = {
        ("w1", "A"): 0.1, ("w1", "B"): 0.25, ("w1", "C"): 1.0,
        ("w2", "A"): 0.5, ("w2", "B"): 0.125, ("w2", "C"): 1.0,
    }
    return PSProblem(
        workers=("w1", "w2"), task_types=("A", "B", "C"),
        arrival_rates={"A": 0.1, "B": 0.1, "C": 0.1},
        service_rates=rates, qualifications=frozenset(rates),
    )


def choose(problem, snapshots, task_type="A"):
    return GTWPolicy(problem, random.Random(42)).choose_worker(
        AllocationRequest("next", task_type, 20.0),
        AllocationContext(now=20.0, operators=tuple(snapshots)),
    )


def test_gtw_subtracts_elapsed_service_and_changes_worker_choice(problem):
    snapshots = (
        OperatorSnapshot("w1", False, 0.0, current_task_type="A", elapsed_service=9.0),
        OperatorSnapshot("w2", False, 0.0, current_task_type="A", elapsed_service=0.0),
    )
    # Old estimates 10 vs 2 selected w2. Remaining estimates 1 vs 2 select w1.
    assert choose(problem, snapshots) == "w1"


def test_gtw_zero_elapsed_uses_full_expected_active_duration(problem):
    snapshots = (
        OperatorSnapshot("w1", False, 0.0, current_task_type="A", elapsed_service=0.0),
        OperatorSnapshot("w2", False, 0.0, current_task_type="A", elapsed_service=0.0),
    )
    assert choose(problem, snapshots) == "w2"  # 2 < 10


def test_gtw_elapsed_beyond_expected_duration_has_zero_active_contribution(problem):
    snapshots = (
        OperatorSnapshot("w1", False, 0.0, current_task_type="A", elapsed_service=12.0),
        OperatorSnapshot("w2", False, 0.0, current_task_type="A", elapsed_service=0.0),
    )
    # Old implementation selected w2; clamped remaining estimates are 0 and 2.
    assert choose(problem, snapshots) == "w1"


def test_gtw_clamps_active_remainder_before_adding_queued_durations(problem):
    snapshots = (
        OperatorSnapshot("w1", False, 0.0, queued_task_types=("B",),
                         current_task_type="A", elapsed_service=12.0),
        OperatorSnapshot("w2", False, 0.0, queued_task_types=("C",),
                         current_task_type="A", elapsed_service=0.0),
    )
    # Correct: max(0, 10-12)+4 = 4 vs 2+1 = 3, so w2.
    # Clamping the whole queue estimate, max(0, 10+4-12), would select w1.
    assert choose(problem, snapshots) == "w2"


def test_gtw_sums_multiple_queued_task_types_at_worker_specific_rates(problem):
    snapshots = (
        OperatorSnapshot("w1", False, 0.0, queued_task_types=("B", "C"),
                         current_task_type="A", elapsed_service=9.0),
        OperatorSnapshot("w2", False, 0.0, queued_task_types=("B",),
                         current_task_type="A", elapsed_service=0.0),
    )
    # Correct estimates: (10-9)+4+1 = 6 vs 2+8 = 10.
    # Old implementation used 10+4+1 = 15 and selected w2 instead.
    assert choose(problem, snapshots) == "w1"


def test_gtw_filters_unqualified_worker_even_when_it_is_idle(problem):
    edge = ("w1", "B")
    problem = replace(problem, qualifications=problem.qualifications - {edge},
                      service_rates={e: rate for e, rate in problem.service_rates.items() if e != edge})
    snapshots = (
        OperatorSnapshot("w1", True, 0.0),
        OperatorSnapshot("w2", False, 0.0, current_task_type="A", elapsed_service=0.5),
    )
    assert choose(problem, snapshots, task_type="B") == "w2"


@pytest.mark.parametrize("order", [("w1", "w2"), ("w2", "w1")])
def test_gtw_lexicographic_tie_break_is_independent_of_snapshot_order(problem, order):
    snapshots = tuple(OperatorSnapshot(worker, False, 0.0,
                                      current_task_type="C", elapsed_service=0.0)
                      for worker in order)
    assert choose(problem, snapshots) == "w1"  # both estimates are 1


def test_gtw_idle_worker_has_no_active_task_contribution(problem):
    snapshots = (
        # Even stale current-task metadata must not contribute when is_free=True.
        OperatorSnapshot("w1", True, 0.0, current_task_type="A", elapsed_service=0.0),
        OperatorSnapshot("w2", False, 0.0, current_task_type="A", elapsed_service=0.0),
    )
    assert choose(problem, snapshots) == "w1"
