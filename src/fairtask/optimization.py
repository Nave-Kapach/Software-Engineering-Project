"""PS, equations (10)-(13), solved by SciPy/HiGHS without a 0.99 cap."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from types import MappingProxyType
from typing import Mapping

import numpy as np
from scipy.optimize import linprog

from .model import Edge, PSProblem


class SolveStatus(str, Enum):
    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    LIMIT_REACHED = "limit_reached"
    UNBOUNDED = "unbounded"
    SOLVER_ERROR = "solver_error"


@dataclass(frozen=True)
class PSResult:
    status: SolveStatus
    message: str
    solver_status: int | None
    probabilities: Mapping[Edge, float]
    workloads: Mapping[str, float]
    z: float | None
    stability_margin: float | None
    strictly_stable: bool | None
    validation_tolerance: float


def solve_ps(problem: PSProblem, *, validation_tolerance: float = 1e-7) -> PSResult:
    """Return an optimum or explicit failure with no usable policy.

    Invalid input raises ValueError (PSProblem validates its data). This tolerance
    verifies solver output; it never changes the mathematical LP constraints.
    strictly_stable conservatively requires a margin greater than the tolerance.
    """
    if not isinstance(problem, PSProblem):
        raise ValueError("problem must be a PSProblem")
    if (isinstance(validation_tolerance, bool)
            or not isinstance(validation_tolerance, (int, float))
            or not isfinite(validation_tolerance) or not 0 < validation_tolerance < 1e-2):
        raise ValueError("validation_tolerance must be finite and between 0 and 0.01")

    def failure(status: SolveStatus, message: str, code: int | None) -> PSResult:
        return PSResult(status, message, code, MappingProxyType({}),
                        MappingProxyType({}), None, None, None, validation_tolerance)

    # Deterministic public-ID ordering; never rely on frozenset iteration order.
    edges = [(i, j) for i in problem.workers for j in problem.task_types
             if (i, j) in problem.qualifications]
    nw, nt, ne = len(problem.workers), len(problem.task_types), len(edges)
    loads = np.zeros((nw, ne + 1))
    equalities = np.zeros((nt, ne + 1))
    for k, (i, j) in enumerate(edges):
        coefficient = problem.arrival_rates[j] / problem.service_rates[i, j]
        if not isfinite(coefficient):
            raise ValueError("arrival/service ratio exceeds floating point range; rescale rates")
        loads[problem.workers.index(i), k] = coefficient
        equalities[problem.task_types.index(j), k] = 1
    upper = np.vstack((loads.copy(), loads.copy()))
    upper[:nw, -1] = -1  # rho_i - z <= 0
    rhs = np.concatenate((np.zeros(nw), np.ones(nw)))  # rho_i <= 1
    objective = np.zeros(ne + 1)
    objective[-1] = 1
    try:
        raw = linprog(objective, A_ub=upper, b_ub=rhs,
                      A_eq=equalities, b_eq=np.ones(nt),
                      bounds=[(0, 1)] * ne + [(0, None)], method="highs")
    except (ValueError, RuntimeError) as exc:
        return failure(SolveStatus.SOLVER_ERROR, str(exc), None)
    status = {0: SolveStatus.OPTIMAL, 1: SolveStatus.LIMIT_REACHED,
              2: SolveStatus.INFEASIBLE, 3: SolveStatus.UNBOUNDED}.get(
                  raw.status, SolveStatus.SOLVER_ERROR)
    if status is not SolveStatus.OPTIMAL:
        return failure(status, str(raw.message), int(raw.status))
    values = np.asarray(raw.x, dtype=float)
    tol = validation_tolerance
    if (values.shape != (ne + 1,) or not np.all(np.isfinite(values))
            or np.any(values < -tol) or np.any(values[:ne] > 1 + tol)
            or np.any(np.abs(equalities @ values - 1) > tol)
            or np.any(upper @ values - rhs > tol)):
        return failure(SolveStatus.SOLVER_ERROR,
                       "Solver output failed independent PS constraint validation", int(raw.status))
    # Clip only numerical bound noise, then independently validate the exported policy.
    values[:ne] = np.clip(values[:ne], 0, 1)
    values[-1] = max(0.0, values[-1])
    utilization = loads @ values
    z = float(values[-1])
    if (np.any(np.abs(equalities @ values - 1) > tol)
            or np.any(utilization > 1 + tol) or np.any(utilization > z + tol)
            or abs(float(np.max(utilization)) - z) > tol):
        return failure(SolveStatus.SOLVER_ERROR,
                       "Exported policy failed PS validation", int(raw.status))
    probabilities = {(i, j): 0.0 for i in problem.workers for j in problem.task_types}
    probabilities.update({edge: float(values[k]) for k, edge in enumerate(edges)})
    workloads = dict(zip(problem.workers, map(float, utilization)))
    margin = 1 - max(workloads.values())
    return PSResult(status, str(raw.message), int(raw.status),
                    MappingProxyType(probabilities), MappingProxyType(workloads),
                    z, margin, margin > tol, tol)
