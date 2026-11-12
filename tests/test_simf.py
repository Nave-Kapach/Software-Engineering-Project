from dataclasses import replace

import numpy as np
import pytest

from fairtask import PSProblem, SimFPSPolicy, SolveStatus, solve_ps
from fairtask.interfaces import AllocationContext, AllocationRequest, OperatorSnapshot


@pytest.fixture
def routing():
    problem = PSProblem(("w1", "w2", "w3"), ("A",), {"A": 5},
                        {("w1", "A"): 1, ("w2", "A"): 3, ("w3", "A"): 6},
                        frozenset({("w1", "A"), ("w2", "A"), ("w3", "A")}))
    result = solve_ps(problem)
    assert result.status is SolveStatus.OPTIMAL
    assert result.probabilities == pytest.approx({("w1", "A"): .1,
                                                 ("w2", "A"): .3, ("w3", "A"): .6})
    return problem, result


def context(problem, free):
    return AllocationContext(1, tuple(OperatorSnapshot(i, i in free, 0)
                                      for i in problem.workers))


REQUEST = AllocationRequest("request-1", "A", 1)


def test_single_free_positive_worker_must_be_selected(routing):
    problem, result = routing
    policy = SimFPSPolicy(problem, result, np.random.default_rng(10))
    assert {policy.choose_worker(REQUEST, context(problem, {"w2"}))
            for _ in range(20)} == {"w2"}


@pytest.mark.parametrize("free,expected", [({"w1", "w2"}, {"w1": .25, "w2": .75}),
                                          (set(), {"w1": .1, "w2": .3, "w3": .6})])
def test_weighted_sampling_free_subset_or_original_distribution(routing, free, expected):
    problem, result = routing
    policy = SimFPSPolicy(problem, result, np.random.default_rng(2026))
    state = context(problem, free)
    draws = [policy.choose_worker(REQUEST, state) for _ in range(4000)]
    assert set(draws) == set(expected)
    # Fixed-seed regression with generous tolerance; no performance experiment.
    for worker, probability in expected.items():
        assert draws.count(worker) / len(draws) == pytest.approx(probability, abs=.03)


def test_zero_mass_free_worker_falls_back_to_original_column():
    problem = PSProblem(("w1", "w2"), ("A", "B"), {"A": 4, "B": 2},
                        {("w1", "A"): 6, ("w1", "B"): 6, ("w2", "A"): 6},
                        frozenset({("w1", "A"), ("w1", "B"), ("w2", "A")}))
    result = solve_ps(problem)
    # A genuine zero-probability qualified edge: B has both workers as qualified,
    # but the supplied routing column puts all mass on w1.
    problem = replace(problem, qualifications=problem.qualifications | {("w2", "B")},
                      service_rates={**problem.service_rates, ("w2", "B"): 6})
    policy = SimFPSPolicy(problem, result, np.random.default_rng(3))
    request = AllocationRequest("b", "B", 1)
    assert policy.choose_worker(request, context(problem, {"w2"})) == "w1"


def test_free_unqualified_worker_never_selected_and_full_ps_integration():
    problem = PSProblem(("w1", "w2"), ("A", "B"), {"A": 4, "B": 2},
                        {("w1", "A"): 6, ("w1", "B"): 6, ("w2", "A"): 6},
                        frozenset({("w1", "A"), ("w1", "B"), ("w2", "A")}))
    result = solve_ps(problem)
    assert result.z == pytest.approx(.5)
    policy = SimFPSPolicy(problem, result, np.random.default_rng(42))
    state = context(problem, {"w2"})
    assert policy.choose_worker(REQUEST, state) == "w2"
    assert policy.choose_worker(AllocationRequest("b", "B", 1), state) == "w1"


@pytest.mark.parametrize("probabilities", [
    {("w1", "A"): -.1, ("w2", "A"): .5, ("w3", "A"): .6},
    {("w1", "A"): float("nan"), ("w2", "A"): .3, ("w3", "A"): .6},
    {("w1", "A"): float("inf"), ("w2", "A"): .3, ("w3", "A"): .6},
    {("w1", "A"): True, ("w2", "A"): 0, ("w3", "A"): 0},
    {("w1", "A"): 0, ("w2", "A"): 0, ("w3", "A"): 0},
    {("w1", "A"): .1, ("w2", "A"): .3, ("w3", "A"): .5},
    {("w1", "A"): 1.1, ("w2", "A"): 0, ("w3", "A"): 0},
    {("w1", "A"): "0.1", ("w2", "A"): .3, ("w3", "A"): .6},
    {},
    None,
])
def test_invalid_probabilities_are_rejected(routing, probabilities):
    problem, result = routing
    with pytest.raises(ValueError, match="probabilit"):
        SimFPSPolicy(problem, replace(result, probabilities=probabilities), np.random.default_rng(1))


def test_positive_probability_on_unqualified_edge_rejected(routing):
    problem, result = routing
    reduced = replace(problem, qualifications=problem.qualifications - {("w1", "A")},
                      service_rates={e: v for e, v in problem.service_rates.items() if e != ("w1", "A")})
    with pytest.raises(ValueError, match="unqualified"):
        SimFPSPolicy(reduced, result, np.random.default_rng(1))


def test_failed_ps_result_rejected(routing):
    problem, result = routing
    with pytest.raises(ValueError, match="optimal"):
        SimFPSPolicy(problem, replace(result, status=SolveStatus.INFEASIBLE), np.random.default_rng(1))


def test_seed_reproduces_decisions_independent_of_snapshot_order(routing):
    problem, result = routing
    a = SimFPSPolicy(problem, result, np.random.default_rng(77))
    b = SimFPSPolicy(problem, result, np.random.default_rng(77))
    state = context(problem, set(problem.workers))
    reverse = replace(state, operators=tuple(reversed(state.operators)))
    assert [a.choose_worker(REQUEST, state) for _ in range(100)] == [
        b.choose_worker(REQUEST, reverse) for _ in range(100)]


@pytest.mark.parametrize("workers", [(), (OperatorSnapshot("unknown", True, 0),),
    (OperatorSnapshot("w1", True, 0), OperatorSnapshot("w1", False, 0)),
    (OperatorSnapshot("w1", "false", 0), OperatorSnapshot("w2", False, 0),
     OperatorSnapshot("w3", False, 0))])
def test_invalid_snapshot_coverage_or_flags(routing, workers):
    problem, result = routing
    policy = SimFPSPolicy(problem, result, np.random.default_rng(1))
    with pytest.raises(ValueError):
        policy.choose_worker(REQUEST, AllocationContext(1, workers))


@pytest.mark.parametrize("allocation_request,now", [(replace(REQUEST, task_type="unknown"), 1),
    (replace(REQUEST, arrival_time=2), 1), (replace(REQUEST, arrival_time=-1), 1),
    (REQUEST, float("nan")), (REQUEST, -1)])
def test_invalid_request_or_time(routing, allocation_request, now):
    problem, result = routing
    policy = SimFPSPolicy(problem, result, np.random.default_rng(1))
    with pytest.raises(ValueError):
        policy.choose_worker(allocation_request, replace(context(problem, set()), now=now))


def test_tiny_positive_free_mass_is_not_treated_as_zero(routing):
    problem, result = routing
    probabilities = {("w1", "A"): 1e-320, ("w2", "A"): .4, ("w3", "A"): .6}
    policy = SimFPSPolicy(problem, replace(result, probabilities=probabilities), np.random.default_rng(1))
    assert policy.choose_worker(REQUEST, context(problem, {"w1"})) == "w1"


def test_policy_copies_probabilities_and_does_not_mutate_input(routing):
    problem, result = routing
    probabilities = dict(result.probabilities)
    policy = SimFPSPolicy(problem, replace(result, probabilities=probabilities), np.random.default_rng(1))
    state = context(problem, {"w1"})
    before = repr(state)
    probabilities["w1", "A"] = 0
    assert policy.choose_worker(REQUEST, state) == "w1"
    assert repr(state) == before


def test_near_unit_column_is_normalized_for_sampling(routing):
    problem, result = routing
    probabilities = {e: p * (1 + 1e-8) for e, p in result.probabilities.items()}
    supplied = replace(result, probabilities=probabilities)
    policy = SimFPSPolicy(problem, supplied, np.random.default_rng(1))
    assert policy.choose_worker(REQUEST, context(problem, set())) in problem.workers
    assert sum(supplied.probabilities.values()) == pytest.approx(1 + 1e-8, abs=1e-12)


@pytest.mark.parametrize("invalid", [0, -1, float("nan"), .1, True])
def test_invalid_policy_tolerance(routing, invalid):
    problem, result = routing
    with pytest.raises(ValueError, match="validation_tolerance"):
        SimFPSPolicy(problem, result, np.random.default_rng(1), validation_tolerance=invalid)


def test_rng_must_be_explicit_generator(routing):
    problem, result = routing
    with pytest.raises(ValueError, match="Generator"):
        SimFPSPolicy(problem, result, 42)
