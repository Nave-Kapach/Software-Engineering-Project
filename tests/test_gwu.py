"""Regression checks for observable busy time at GWU decision time."""

import random

from fairtask.experiments import GWUPolicy
from fairtask.interfaces import AllocationContext, AllocationRequest, OperatorSnapshot
from fairtask.model import PSProblem


def _policy():
    problem = PSProblem(
        workers=("w1", "w2"), task_types=("A",), arrival_rates={"A": 0.1},
        service_rates={("w1", "A"): 1.0, ("w2", "A"): 1.0},
        qualifications=frozenset({("w1", "A"), ("w2", "A")}),
    )
    return GWUPolicy(problem, random.Random(42))


def test_gwu_counts_elapsed_active_service_before_selecting_worker():
    context = AllocationContext(now=5.0, operators=(
        OperatorSnapshot("w1", False, busy_time=0.0,
                         current_task_type="A", elapsed_service=5.0),
        OperatorSnapshot("w2", True, busy_time=1.0),
    ))
    # Completed time alone selects w1 (0 < 1). Observable total time selects
    # w2 (1 < 0+5), without knowing when w1's active service will finish.
    assert _policy().choose_worker(AllocationRequest("next", "A", 5.0), context) == "w2"


def test_gwu_adds_active_elapsed_to_completed_busy_time():
    context = AllocationContext(now=10.0, operators=(
        OperatorSnapshot("w1", False, busy_time=2.0,
                         current_task_type="A", elapsed_service=3.0),
        OperatorSnapshot("w2", True, busy_time=4.0),
    ))
    assert _policy().choose_worker(AllocationRequest("next", "A", 10.0), context) == "w2"


def test_gwu_ignores_elapsed_service_for_an_idle_worker():
    context = AllocationContext(now=10.0, operators=(
        OperatorSnapshot("w1", True, busy_time=1.0, elapsed_service=9.0),
        OperatorSnapshot("w2", True, busy_time=2.0),
    ))
    assert _policy().choose_worker(AllocationRequest("next", "A", 10.0), context) == "w1"
