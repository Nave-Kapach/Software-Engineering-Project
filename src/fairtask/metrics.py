"""Evaluation metrics and constraint validation for FairTask simulation runs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from fairtask.model import PSProblem
from fairtask.simulator.simulator import EventSimulator, TaskLog


@dataclass(frozen=True)
class SimulationMetrics:
    """Measured metrics from a completed EventSimulator run."""

    policy_name: str
    total_time: float
    total_arrivals: int
    completed_tasks: int
    uncompleted_tasks: int
    is_valid: bool
    validation_errors: tuple[str, ...]
    # FAIR-S (Service provider fairness)
    worker_utilizations: dict[str, float]
    fair_s: float  # max_i utilization_i (paper definition)
    utilization_spread: float  # max_i - min_i utilization
    jain_fairness_s: float
    # FAIR-T (Task fairness)
    mean_wait_by_type: dict[str, float]
    relative_wait_by_type: dict[str, float]
    fair_t: float  # max_j (mean_wait_j / expected_service_j) per SPEC.md
    fair_t_raw: float  # max_j mean_wait_j
    mean_wait_overall: float
    p95_wait_overall: float
    # Performance
    runtime_seconds: float


def validate_simulation_logs(
    problem: PSProblem,
    logs: Sequence[TaskLog],
) -> tuple[str, ...]:
    """Verify every completed task respected qualifications and causality."""
    errors: list[str] = []
    seen_ids: set[str] = set()

    for log in logs:
        if log.task_id in seen_ids:
            errors.append(f"Duplicate task completion logged: {log.task_id}")
        seen_ids.add(log.task_id)

        if (log.worker_id, log.task_type) not in problem.qualifications:
            errors.append(
                f"Constraint violation: worker '{log.worker_id}' is not qualified "
                f"for task type '{log.task_type}' (task '{log.task_id}')."
            )
        if log.start_service_time < log.arrival_time - 1e-12:
            errors.append(
                f"Causality violation on task '{log.task_id}': "
                f"start ({log.start_service_time}) < arrival ({log.arrival_time})."
            )
        if log.end_service_time < log.start_service_time - 1e-12:
            errors.append(
                f"Duration violation on task '{log.task_id}': "
                f"end ({log.end_service_time}) < start ({log.start_service_time})."
            )

    return tuple(errors)


def _reference_service_duration(problem: PSProblem, task_type: str) -> float:
    """Mean service duration 1/mu_ij averaged over qualified workers for type j."""
    qualified_rates = [
        problem.service_rates[(w, task_type)]
        for w in problem.workers
        if (w, task_type) in problem.qualifications
    ]
    if not qualified_rates:
        raise ValueError(f"Task type '{task_type}' has no qualified workers.")
    mean_rate = sum(qualified_rates) / len(qualified_rates)
    return 1.0 / mean_rate


def compute_metrics(
    problem: PSProblem,
    sim: EventSimulator,
    *,
    policy_name: str,
    total_arrivals: int,
    runtime_seconds: float = 0.0,
) -> SimulationMetrics:
    """Compute FAIR-S, FAIR-T, wait statistics, and constraint checks from a simulator."""
    logs = sim.completed_tasks_log
    errors = list(validate_simulation_logs(problem, logs))

    uncompleted = total_arrivals - len(logs)
    if uncompleted > 0:
        errors.append(
            f"Incomplete run: {uncompleted} of {total_arrivals} tasks did not finish."
        )

    total_time = float(sim.clock)
    if total_time <= 0.0 and logs:
        errors.append("Non-positive simulation clock with completed tasks.")

    # 1. FAIR-S: Worker utilization U_i = busy_time_total_i / total_time
    worker_utilizations: dict[str, float] = {}
    for worker_id in problem.workers:
        state = sim.operator_states[worker_id]
        util = (state.busy_time_total / total_time) if total_time > 0.0 else 0.0
        worker_utilizations[worker_id] = util

    util_values = list(worker_utilizations.values())
    fair_s = max(util_values) if util_values else 0.0
    util_spread = (max(util_values) - min(util_values)) if util_values else 0.0

    sum_u = sum(util_values)
    sum_u_sq = sum(u * u for u in util_values)
    jain_s = (
        (sum_u * sum_u) / (len(util_values) * sum_u_sq)
        if sum_u_sq > 0.0
        else 1.0
    )

    # 2. FAIR-T: Expected relative waiting per task type
    waits_by_type: dict[str, list[float]] = {t: [] for t in problem.task_types}
    all_waits: list[float] = []

    for log in logs:
        wait = max(0.0, log.start_service_time - log.arrival_time)
        waits_by_type[log.task_type].append(wait)
        all_waits.append(wait)

    mean_wait_by_type: dict[str, float] = {}
    relative_wait_by_type: dict[str, float] = {}

    for task_type in problem.task_types:
        type_waits = waits_by_type[task_type]
        mean_w = (sum(type_waits) / len(type_waits)) if type_waits else 0.0
        mean_wait_by_type[task_type] = mean_w
        ref_service = _reference_service_duration(problem, task_type)
        relative_wait_by_type[task_type] = mean_w / ref_service

    fair_t = max(relative_wait_by_type.values()) if relative_wait_by_type else 0.0
    fair_t_raw = max(mean_wait_by_type.values()) if mean_wait_by_type else 0.0

    if all_waits:
        sorted_waits = sorted(all_waits)
        mean_wait_overall = sum(sorted_waits) / len(sorted_waits)
        p95_idx = min(len(sorted_waits) - 1, math.ceil(0.95 * len(sorted_waits)) - 1)
        p95_wait_overall = sorted_waits[p95_idx]
    else:
        mean_wait_overall = 0.0
        p95_wait_overall = 0.0

    return SimulationMetrics(
        policy_name=policy_name,
        total_time=total_time,
        total_arrivals=total_arrivals,
        completed_tasks=len(logs),
        uncompleted_tasks=uncompleted,
        is_valid=(len(errors) == 0),
        validation_errors=tuple(errors),
        worker_utilizations=worker_utilizations,
        fair_s=fair_s,
        utilization_spread=util_spread,
        jain_fairness_s=jain_s,
        mean_wait_by_type=mean_wait_by_type,
        relative_wait_by_type=relative_wait_by_type,
        fair_t=fair_t,
        fair_t_raw=fair_t_raw,
        mean_wait_overall=mean_wait_overall,
        p95_wait_overall=p95_wait_overall,
        runtime_seconds=runtime_seconds,
    )