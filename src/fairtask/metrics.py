"""Evaluation metrics and constraint validation for FairTask simulation runs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Sequence

from fairtask.model import PSProblem
from fairtask.simulator.simulator import EventSimulator, TaskLog


FAIR_S_DEFINITION = (
    "max_i(sum_tasks_i(max(0, min(service_end, H) - max(service_start, 0))) / H)"
)
_UTILIZATION_TOLERANCE = 1e-9
# Absolute tolerance in problem.time_unit, used only for ordering/overlap checks.
# Non-finite values and negative timestamps are never tolerated or corrected.
_TIME_TOLERANCE = 1e-12


@dataclass(frozen=True)
class SimulationMetrics:
    """Measured metrics from a completed EventSimulator run."""

    policy_name: str
    total_time: float  # full simulation completion time, including queue drain
    total_arrivals: int
    completed_tasks: int
    uncompleted_tasks: int
    is_valid: bool
    validation_errors: tuple[str, ...]
    # FAIR-S (Service provider fairness)
    measurement_start: float
    measurement_end: float
    measurement_duration: float
    fair_s_definition: str
    worker_utilizations: dict[str, float]
    fair_s: float  # max_i utilization_i (paper definition)
    utilization_spread: float  # max_i - min_i utilization
    jain_fairness_s: float
    # FAIR-T (Task fairness)
    mean_wait_by_type: dict[str, float]
    relative_wait_by_type: dict[str, float]
    fair_t: float  # max_j mean over completed type-j tasks of wait * assigned mu_ij
    fair_t_raw: float  # max_j mean_wait_j
    mean_wait_overall: float
    p95_wait_overall: float
    # Performance
    runtime_seconds: float


def validate_simulation_logs(
    problem: PSProblem,
    logs: Sequence[TaskLog],
) -> tuple[str, ...]:
    """Validate IDs, timestamps and full-timeline single-worker service intervals.

    Adjacent intervals and timing differences up to 1e-12 model time units are
    accepted. The overlap check covers all services, including those after H.
    Zero-duration services occupy no interval. No input values are modified.
    """
    errors, _ = _validate_simulation_logs(problem, logs)
    return errors


def _is_finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _validate_simulation_logs(
    problem: PSProblem,
    logs: Sequence[TaskLog],
) -> tuple[tuple[str, ...], bool]:
    """Return diagnostics and whether fairness calculations can safely use logs."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    calculations_safe = True
    intervals: dict[str, list[tuple[float, float, str]]] = {w: [] for w in problem.workers}

    for index, log in enumerate(logs):
        if not isinstance(log.task_id, str) or not log.task_id.strip():
            errors.append(f"Task ID must be a nonempty string (log {index}).")
        elif log.task_id in seen_ids:
            errors.append(f"Duplicate task completion logged: {log.task_id}")
        else:
            seen_ids.add(log.task_id)

        worker_known = isinstance(log.worker_id, str) and log.worker_id in problem.workers
        type_known = isinstance(log.task_type, str) and log.task_type in problem.task_types
        if not worker_known:
            errors.append(f"Unknown or invalid worker ID {log.worker_id!r} (log {index}).")
            calculations_safe = False
        if not type_known:
            errors.append(f"Unknown or invalid task type {log.task_type!r} (log {index}).")
            calculations_safe = False
        if worker_known and type_known and (log.worker_id, log.task_type) not in problem.qualifications:
            errors.append(
                f"Constraint violation: worker '{log.worker_id}' is not qualified "
                f"for task type '{log.task_type}' (task '{log.task_id}')."
            )
            calculations_safe = False

        times = (log.arrival_time, log.start_service_time, log.end_service_time)
        times_finite = True
        for field, value in zip(
            ("arrival_time", "start_service_time", "end_service_time"), times
        ):
            if not _is_finite_number(value):
                errors.append(f"{field} must be a finite number (log {index}, task {log.task_id!r}).")
                times_finite = False
                calculations_safe = False
            elif value < 0.0:
                errors.append(f"Negative {field}: {value} (log {index}, task {log.task_id!r}).")

        # Comparisons and sorting must never see malformed or non-finite times.
        if not times_finite:
            continue
        if log.start_service_time < log.arrival_time - _TIME_TOLERANCE:
            errors.append(
                f"Causality violation on task '{log.task_id}': "
                f"start ({log.start_service_time}) < arrival ({log.arrival_time})."
            )
        if log.end_service_time < log.start_service_time - _TIME_TOLERANCE:
            errors.append(
                f"Duration violation on task '{log.task_id}': "
                f"end ({log.end_service_time}) < start ({log.start_service_time})."
            )

        if worker_known and log.end_service_time > log.start_service_time:
            intervals[log.worker_id].append(
                (log.start_service_time, log.end_service_time, f"log {index} ({log.task_id!r})")
            )

    for worker_id, services in intervals.items():
        latest_end = -math.inf
        latest_task = ""
        for start, end, task in sorted(services):
            if start < latest_end - _TIME_TOLERANCE:
                errors.append(
                    f"Overlapping service intervals for worker '{worker_id}': "
                    f"{task} starts at {start} before {latest_task} ends at {latest_end}."
                )
            # Keep the furthest end, including for nested intervals.
            if end > latest_end:
                latest_end, latest_task = end, task

    return tuple(errors), calculations_safe


def compute_metrics(
    problem: PSProblem,
    sim: EventSimulator,
    *,
    policy_name: str,
    total_arrivals: int,
    measurement_horizon: float,
    runtime_seconds: float = 0.0,
) -> SimulationMetrics:
    """Compute fairness, raw wait statistics, and simulation constraint checks.

    FAIR-T is the maximum per-type mean of each completed task's wait multiplied
    by its assigned worker's service rate. Normalize before averaging; raw wait
    statistics remain in the model's time unit.

    FAIR-S, utilization spread and Jain fairness use service overlap with [0, H],
    where H is the explicit measurement_horizon in the problem's time unit.
    The simulator must still drain all tasks. total_time remains sim.clock.
    H must be finite and positive, except H=0 is allowed for an empty run
    (zero utilizations, FAIR-S=spread=0 and Jain=1 by convention).

    Invalid logs/counts/clock are reported through is_valid/validation_errors.
    Unsafe log timestamps or assignment keys produce NaN fairness/wait metrics,
    rather than silently dropping records or raising dictionary lookup errors.
    Finite diagnostic calculations remain available for other invalid runs.
    Malformed total_arrivals (not a nonnegative integer) raises ValueError,
    as does an invalid measurement horizon. Inputs are never repaired.
    """
    logs = sim.completed_tasks_log
    if (isinstance(total_arrivals, bool) or not isinstance(total_arrivals, Integral)
            or total_arrivals < 0):
        raise ValueError("total_arrivals must be a nonnegative integer.")
    measurement_end = float(measurement_horizon)
    if not math.isfinite(measurement_end) or measurement_end < 0.0:
        raise ValueError("measurement_horizon must be finite and nonnegative.")
    if measurement_end == 0.0 and (total_arrivals != 0 or logs):
        raise ValueError("measurement_horizon must be positive for a nonempty run.")

    log_errors, calculations_safe = _validate_simulation_logs(problem, logs)
    errors = list(log_errors)

    uncompleted = total_arrivals - len(logs)
    if uncompleted > 0:
        errors.append(
            f"Incomplete run: {uncompleted} of {total_arrivals} tasks did not finish."
        )
    elif uncompleted < 0:
        errors.append(
            f"Excess completions: {len(logs)} completed tasks exceed {total_arrivals} arrivals."
        )

    total_time = float(sim.clock) if isinstance(sim.clock, Real) else math.nan
    if not _is_finite_number(sim.clock):
        errors.append("Simulation clock must be a finite number.")
    elif total_time < 0.0:
        errors.append("Simulation clock must be nonnegative.")
    elif total_time == 0.0 and logs:
        errors.append("Non-positive simulation clock with completed tasks.")
    if _is_finite_number(sim.clock):
        latest_completion = max(
            (log.end_service_time for log in logs if _is_finite_number(log.end_service_time)),
            default=0.0,
        )
        if total_time < latest_completion - _TIME_TOLERANCE:
            errors.append(
                f"Simulation clock ({total_time}) is earlier than the latest "
                f"completion ({latest_completion})."
            )

    if not calculations_safe:
        # Preserve the result/diagnostics contract; NaN explicitly means undefined.
        return SimulationMetrics(
            policy_name=policy_name,
            total_time=total_time,
            total_arrivals=total_arrivals,
            completed_tasks=len(logs),
            uncompleted_tasks=uncompleted,
            is_valid=False,
            validation_errors=tuple(errors),
            measurement_start=0.0,
            measurement_end=measurement_end,
            measurement_duration=measurement_end,
            fair_s_definition=FAIR_S_DEFINITION,
            worker_utilizations={w: math.nan for w in problem.workers},
            fair_s=math.nan,
            utilization_spread=math.nan,
            jain_fairness_s=math.nan,
            mean_wait_by_type={t: math.nan for t in problem.task_types},
            relative_wait_by_type={t: math.nan for t in problem.task_types},
            fair_t=math.nan,
            fair_t_raw=math.nan,
            mean_wait_overall=math.nan,
            p95_wait_overall=math.nan,
            runtime_seconds=runtime_seconds,
        )

    # 1. FAIR-S: service time observed within the common [0, H] window only.
    service_overlaps: dict[str, list[float]] = {w: [] for w in problem.workers}
    for log in logs:
        service_overlaps[log.worker_id].append(
            max(
                0.0,
                min(log.end_service_time, measurement_end) - max(log.start_service_time, 0.0),
            )
        )

    worker_utilizations: dict[str, float] = {}
    for worker_id in problem.workers:
        busy_in_window = math.fsum(service_overlaps[worker_id])
        util = busy_in_window / measurement_end if measurement_end > 0.0 else 0.0
        worker_utilizations[worker_id] = util
        if util > 1.0 + _UTILIZATION_TOLERANCE:
            errors.append(
                f"Worker '{worker_id}' utilization exceeds 1 in the measurement "
                f"window: {util}; service intervals must not overlap."
            )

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
    normalized_waits_by_type: dict[str, list[float]] = {t: [] for t in problem.task_types}
    all_waits: list[float] = []

    for log in logs:
        wait = max(0.0, log.start_service_time - log.arrival_time)
        waits_by_type[log.task_type].append(wait)
        normalized_waits_by_type[log.task_type].append(
            (log.start_service_time - log.arrival_time)
            * problem.service_rates[(log.worker_id, log.task_type)]
        )
        all_waits.append(wait)

    mean_wait_by_type: dict[str, float] = {}
    relative_wait_by_type: dict[str, float] = {}

    for task_type in problem.task_types:
        type_waits = waits_by_type[task_type]
        mean_w = (sum(type_waits) / len(type_waits)) if type_waits else 0.0
        mean_wait_by_type[task_type] = mean_w
        normalized_waits = normalized_waits_by_type[task_type]
        relative_wait_by_type[task_type] = (
            sum(normalized_waits) / len(normalized_waits) if normalized_waits else 0.0
        )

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
        measurement_start=0.0,
        measurement_end=measurement_end,
        measurement_duration=measurement_end,
        fair_s_definition=FAIR_S_DEFINITION,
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
