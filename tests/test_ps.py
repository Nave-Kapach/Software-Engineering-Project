from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from fairtask import PSProblem, SolveStatus, solve_ps


def manual_problem():
    return PSProblem(
        ("w1", "w2"), ("A", "B"), {"A": 4, "B": 2},
        {("w1", "A"): 6, ("w1", "B"): 6, ("w2", "A"): 6},
        frozenset({("w1", "A"), ("w1", "B"), ("w2", "A")}),
    )


def test_identical_workers_one_type():
    problem = PSProblem(("w1", "w2"), ("A",), {"A": 4},
                        {("w1", "A"): 6, ("w2", "A"): 6},
                        frozenset({("w1", "A"), ("w2", "A")}))
    result = solve_ps(problem)
    assert result.status is SolveStatus.OPTIMAL
    assert result.z == pytest.approx(1 / 3)
    assert result.probabilities == pytest.approx({("w1", "A"): .5, ("w2", "A"): .5})


def test_manual_example_and_independent_constraints():
    problem = manual_problem()
    result = solve_ps(problem)
    assert result.status is SolveStatus.OPTIMAL
    assert result.z == pytest.approx(.5, abs=1e-8)
    assert result.probabilities == pytest.approx({("w1", "A"): .25, ("w2", "A"): .75,
                                                 ("w1", "B"): 1, ("w2", "B"): 0})
    for j in problem.task_types:
        assert sum(result.probabilities[i, j] for i in problem.workers) == pytest.approx(1)
    for edge, value in result.probabilities.items():
        assert 0 <= value <= 1
        if edge not in problem.qualifications:
            assert value == 0
    independently_computed = {
        i: sum(problem.arrival_rates[j] * result.probabilities[i, j] /
               problem.service_rates[i, j] for j in problem.task_types
               if (i, j) in problem.qualifications) for i in problem.workers}
    assert result.workloads == pytest.approx(independently_computed)
    assert max(independently_computed.values()) == pytest.approx(result.z)
    assert result.strictly_stable is True


def test_heterogeneous_service_rates():
    problem = PSProblem(("slow", "fast"), ("A",), {"A": 6},
                        {("slow", "A"): 3, ("fast", "A"): 9},
                        frozenset({("slow", "A"), ("fast", "A")}))
    result = solve_ps(problem)
    assert result.status is SolveStatus.OPTIMAL
    assert result.probabilities["slow", "A"] == pytest.approx(.25)
    assert result.probabilities["fast", "A"] == pytest.approx(.75)
    assert result.z == pytest.approx(.5)


def test_consistent_time_unit_conversion_leaves_solution_unchanged():
    hourly = manual_problem()
    seconds = replace(hourly, time_unit="second",
                      arrival_rates={j: v / 3600 for j, v in hourly.arrival_rates.items()},
                      service_rates={e: v / 3600 for e, v in hourly.service_rates.items()})
    a, b = solve_ps(hourly), solve_ps(seconds)
    assert b.z == pytest.approx(a.z)
    assert b.probabilities == pytest.approx(dict(a.probabilities))


@pytest.mark.parametrize("arrival", [5.97, 6])
def test_original_cap_allows_above_point_99_and_boundary(arrival):
    problem = PSProblem(("w",), ("A",), {"A": arrival}, {("w", "A"): 6},
                        frozenset({("w", "A")}))
    result = solve_ps(problem)
    assert result.status is SolveStatus.OPTIMAL
    assert result.z == pytest.approx(arrival / 6)
    assert result.strictly_stable is (arrival < 6)
    assert result.stability_margin == pytest.approx(1 - arrival / 6)


@pytest.mark.parametrize("kind", ["total_overload", "local_bottleneck", "uncovered", "no_edges"])
def test_infeasible_problems_have_no_policy(kind):
    base = manual_problem()
    if kind == "total_overload":
        problem = replace(base, arrival_rates={"A": 11, "B": 2})
    elif kind == "local_bottleneck":
        problem = replace(base, arrival_rates={"A": 1, "B": 7})
    else:
        edges = frozenset() if kind == "no_edges" else frozenset({("w1", "A"), ("w2", "A")})
        problem = replace(base, qualifications=edges,
                          service_rates={e: 6 for e in edges})
    result = solve_ps(problem)
    assert result.status is SolveStatus.INFEASIBLE
    assert result.solver_status == 2
    assert result.z is None
    assert result.strictly_stable is None
    assert not result.probabilities and not result.workloads


@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf"), True, "4"])
def test_invalid_arrival_rates(value):
    with pytest.raises(ValueError, match="positive number"):
        replace(manual_problem(), arrival_rates={"A": value, "B": 2})


@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf"), True, "6"])
def test_invalid_service_rates(value):
    services = dict(manual_problem().service_rates)
    services["w1", "A"] = value
    with pytest.raises(ValueError, match="positive number"):
        replace(manual_problem(), service_rates=services)


@pytest.mark.parametrize("change", [
    {"workers": ()}, {"workers": ("w1", "w1")}, {"task_types": ("",)},
    {"arrival_rates": {"A": 4}}, {"service_rates": {}},
    {"qualifications": frozenset({("unknown", "A")})}, {"time_unit": ""},
])
def test_invalid_structure(change):
    with pytest.raises(ValueError):
        replace(manual_problem(), **change)


def test_input_is_copied_and_outputs_are_read_only():
    rates = {"A": 4, "B": 2}
    problem = replace(manual_problem(), arrival_rates=rates)
    rates["A"] = 100
    assert problem.arrival_rates["A"] == 4
    result = solve_ps(problem)
    with pytest.raises(TypeError):
        result.probabilities["w1", "A"] = 1


@pytest.mark.parametrize("code,status", [(1, SolveStatus.LIMIT_REACHED),
                                        (3, SolveStatus.UNBOUNDED),
                                        (4, SolveStatus.SOLVER_ERROR)])
def test_nonoptimal_solver_status_is_not_a_policy(monkeypatch, code, status):
    monkeypatch.setattr("fairtask.optimization.linprog",
                        lambda *a, **kw: SimpleNamespace(status=code, message="test status"))
    result = solve_ps(manual_problem())
    assert result.status is status
    assert result.z is None and not result.probabilities


def test_solver_exception_is_reported(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("test solver failure")
    monkeypatch.setattr("fairtask.optimization.linprog", fail)
    result = solve_ps(manual_problem())
    assert result.status is SolveStatus.SOLVER_ERROR
    assert "test solver failure" in result.message


def test_invalid_solver_output_is_rejected(monkeypatch):
    monkeypatch.setattr("fairtask.optimization.linprog", lambda *a, **kw:
                        SimpleNamespace(status=0, message="claimed success", x=np.zeros(4)))
    assert solve_ps(manual_problem()).status is SolveStatus.SOLVER_ERROR


@pytest.mark.parametrize("tolerance", [0, -1, .1, float("nan"), True])
def test_invalid_validation_tolerance(tolerance):
    with pytest.raises(ValueError):
        solve_ps(manual_problem(), validation_tolerance=tolerance)
