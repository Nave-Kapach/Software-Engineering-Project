"""Run a small FairTask example from incoming tasks to validated metrics."""

from collections import Counter
import random

import numpy as np

from fairtask import PSProblem, SimFPSPolicy, SolveStatus, solve_ps
from fairtask.experiments import GTWPolicy, GWUPolicy
from fairtask.metrics import compute_metrics
from fairtask.simulator.simulator import EventSimulator


def main() -> None:
    arrivals = [
        (0.0, "T1", "Review"),
        (1.0, "T2", "Recovery"),
        (2.0, "T3", "Review"),
        (7.0, "T4", "Review"),
        (12.0, "T5", "Recovery"),
        (30.0, "T6", "Review"),
    ]
    horizon = arrivals[-1][0]
    counts = Counter(task_type for _, _, task_type in arrivals)
    qualifications = frozenset({
        ("OP-1", "Review"), ("OP-1", "Recovery"), ("OP-2", "Review"),
    })
    service_rate = 0.20
    problem = PSProblem(
        workers=("OP-1", "OP-2"),
        task_types=("Review", "Recovery"),
        arrival_rates={task_type: count / horizon for task_type, count in counts.items()},
        service_rates=dict.fromkeys(qualifications, service_rate),
        qualifications=qualifications,
        time_unit="minute",
    )
    seed = 42
    print("FairTask live demo | Synthetic example, not final experiment results")
    print(f"Time unit: minutes | Seed: {seed} | Shared arrival window: [0, {horizon:g}]")

    print("\n1. Operator qualifications")
    for worker in problem.workers:
        skills = [
            task_type for task_type in problem.task_types if (worker, task_type) in qualifications
        ]
        print(f"  {worker}: {', '.join(skills)}")
    print(f"  Mean service time for every qualified pair: {1 / service_rate:g} min")

    print("\n2. Incoming tasks")
    print(f"  {'Task':<6} {'Type':<10} {'Arrival (min)':>13}")
    for arrival, task_id, task_type in arrivals:
        print(f"  {task_id:<6} {task_type:<10} {arrival:>13.2f}")

    result = solve_ps(problem)
    if result.status is not SolveStatus.OPTIMAL or result.z is None:
        raise SystemExit(f"PS failed: {result.message}")

    print("\n3. PS allocation probabilities by task type")
    print(f"  Status: {result.status.value} | Predicted peak utilization z: {result.z:.3f}")
    type_columns = " ".join(f"{task_type:>9}" for task_type in problem.task_types)
    print(f"  {'Operator':<10} {type_columns}")
    for worker in problem.workers:
        probabilities = " ".join(
            f"{result.probabilities[worker, task_type]:>9.1%}" for task_type in problem.task_types
        )
        print(f"  {worker:<10} {probabilities}")

    policies = (
        ("SIM-F(PS)", SimFPSPolicy(problem, result, np.random.default_rng(seed))),
        ("GTW", GTWPolicy(problem, random.Random(seed))),
        ("GWU", GWUPolicy(problem, random.Random(seed))),
    )
    print("\n4. Completed tasks by policy")
    expected = Counter(arrivals)
    comparison = []
    for name, policy in policies:
        # The simulator samples service times using the standard library RNG.
        random.seed(seed)
        sim = EventSimulator(problem, policy)
        sim.run(arrivals)
        logs = sim.completed_tasks_log
        metrics = compute_metrics(
            problem, sim, policy_name=name, total_arrivals=len(arrivals),
            measurement_horizon=horizon,
        )
        if not metrics.is_valid:
            raise SystemExit(f"{name} validation failed: {'; '.join(metrics.validation_errors)}")
        if Counter((log.arrival_time, log.task_id, log.task_type) for log in logs) != expected:
            raise SystemExit(f"{name} validation failed: completions differ from arrivals")

        print(f"\n{name}")
        print(
            f"  {'Task':<6} {'Type':<10} {'Operator':<8}"
            f" {'Arrival':>8} {'Start':>8} {'End':>8} {'Wait':>8}"
        )
        for log in sorted(logs, key=lambda log: (log.arrival_time, log.task_id)):
            wait = log.start_service_time - log.arrival_time
            print(
                f"  {log.task_id:<6} {log.task_type:<10} {log.worker_id:<8}"
                f" {log.arrival_time:>8.2f} {log.start_service_time:>8.2f}"
                f" {log.end_service_time:>8.2f} {wait:>8.2f}"
            )
        print(
            f"  PASS: {metrics.completed_tasks}/{len(arrivals)} tasks completed;"
            " all assignments qualified."
        )
        comparison.append(metrics)

    print("\n5. Policy comparison (lower is better)")
    print(f"  {'Policy':<10} {'FAIR-S':>8} {'FAIR-T':>8} {'Mean wait (min)':>16}")
    for metrics in comparison:
        print(
            f"  {metrics.policy_name:<10} {metrics.fair_s:>8.3f} {metrics.fair_t:>8.3f}"
            f" {metrics.mean_wait_overall:>16.3f}"
        )
    print("  FAIR-S: peak operator busy fraction within the arrival window.")
    print("  FAIR-T: largest type average of wait multiplied by assigned service rate.")
    print("  Waiting metrics include tasks completed after the arrival window.")


if __name__ == "__main__":
    main()
