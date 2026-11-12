"""Controlled 3x3 experimental matrix comparing SIM-F(PS), GTW, and GWU."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Sequence

from fairtask.data_loaders import load_nyc311_dataset
from fairtask.interfaces import AllocationContext, AllocationPolicy, AllocationRequest
from fairtask.metrics import SimulationMetrics, compute_metrics
from fairtask.model import PSProblem
from fairtask.optimization import PSResult, SolveStatus, solve_ps
from fairtask.policies.gtw_policy import GTWPolicy
from fairtask.policies.gwu_policy import GWUPolicy
from fairtask.simulator.simulator import EventSimulator


class SIMFPolicy(AllocationPolicy):
    """Algorithm 2 (SIM-F(PS)) from Trabelsi, Xu & Kraus (2024).

    Routes an arriving task of type j to a free qualified worker proportional
    to LP probability x_ij; if all qualified workers with positive mass are
    busy, falls back to sampling among all qualified workers via x_ij.
    """

    def __init__(self, problem: PSProblem, ps_result: PSResult, rng: random.Random):
        if ps_result.status is not SolveStatus.OPTIMAL:
            raise ValueError(f"Cannot build SIM-F policy from non-optimal LP: {ps_result.status}")
        self.problem = problem
        self.ps_result = ps_result
        self.rng = rng

    def _weighted_choice(self, candidates: Sequence[str], task_type: str) -> str:
        weights = [max(0.0, self.ps_result.probabilities[(w, task_type)]) for w in candidates]
        total = sum(weights)
        if total <= 0.0:
            return self.rng.choice(list(candidates))
        threshold = self.rng.random() * total
        cumulative = 0.0
        for worker_id, weight in zip(candidates, weights):
            cumulative += weight
            if threshold <= cumulative:
                return worker_id
        return candidates[-1]

    def choose_worker(self, request: AllocationRequest, context: AllocationContext) -> str:
        qualified_ops = [
            op for op in context.operators
            if (op.worker_id, request.task_type) in self.problem.qualifications
        ]
        if not qualified_ops:
            raise RuntimeError(f"No qualified worker for task type '{request.task_type}'")

        free_qualified = [op.worker_id for op in qualified_ops if op.is_free]
        free_mass = sum(
            max(0.0, self.ps_result.probabilities[(w, request.task_type)])
            for w in free_qualified
        )
        if free_qualified and free_mass > 1e-12:
            return self._weighted_choice(free_qualified, request.task_type)

        all_qualified = [op.worker_id for op in qualified_ops]
        return self._weighted_choice(all_qualified, request.task_type)


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_group: str
    level_label: str
    target_load: float
    skill_overlap: float
    speed_heterogeneity: float
    num_workers: int = 6
    top_k_types: int = 4
    max_requests: int = 400


def build_default_experiment_grid() -> list[ExperimentConfig]:
    """Build 3 experimental variables x 3 levels each (9 distinct configurations)."""
    grid: list[ExperimentConfig] = []

    # Variable 1: System Load (demand-to-capacity ratio rho)
    for load in (0.55, 0.75, 0.90):
        grid.append(
            ExperimentConfig(
                experiment_group="1_system_load",
                level_label=f"rho={load:.2f}",
                target_load=load,
                skill_overlap=0.65,
                speed_heterogeneity=1.75,
            )
        )

    # Variable 2: Operator Skill Overlap (qualification graph density)
    for overlap in (0.35, 0.65, 1.00):
        grid.append(
            ExperimentConfig(
                experiment_group="2_skill_overlap",
                level_label=f"overlap={overlap:.2f}",
                target_load=0.75,
                skill_overlap=overlap,
                speed_heterogeneity=1.75,
            )
        )

    # Variable 3: Worker Speed Heterogeneity
    for speed in (1.00, 1.75, 2.50):
        grid.append(
            ExperimentConfig(
                experiment_group="3_speed_heterogeneity",
                level_label=f"speed_ratio={speed:.2f}",
                target_load=0.75,
                skill_overlap=0.65,
                speed_heterogeneity=speed,
            )
        )

    return grid


def run_single_trial(
    problem: PSProblem,
    arrivals: Sequence[tuple[float, str, str]],
    policy_name: str,
    seed: int,
    ps_result: PSResult | None = None,
) -> SimulationMetrics:
    """Run one deterministic-seed simulation trial for a given policy."""
    random.seed(seed)
    rng = random.Random(seed)

    t0 = time.perf_counter()
    if policy_name == "SIM-F(PS)":
        resolved_ps = ps_result if ps_result is not None else solve_ps(problem)
        policy: AllocationPolicy = SIMFPolicy(problem, resolved_ps, rng)
    elif policy_name == "GTW":
        policy = GTWPolicy(problem, rng)
    elif policy_name == "GWU":
        policy = GWUPolicy(problem, rng)
    else:
        raise ValueError(f"Unknown policy name: {policy_name}")

    sim = EventSimulator(problem, policy)
    sim.run(list(arrivals))
    elapsed = time.perf_counter() - t0

    return compute_metrics(
        problem,
        sim,
        policy_name=policy_name,
        total_arrivals=len(arrivals),
        runtime_seconds=elapsed,
    )


def run_all_experiments(
    csv_path: str | Path = "data/nyc_311_sample.csv",
    output_dir: str | Path = "results",
    seeds: Sequence[int] = tuple(range(100, 110)),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Execute the full 3x3 experimental matrix across 10 seeds and export CSVs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    policies = ("SIM-F(PS)", "GTW", "GWU")
    grid = build_default_experiment_grid()
    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for cfg in grid:
        loaded = load_nyc311_dataset(
            csv_path,
            top_k_types=cfg.top_k_types,
            num_workers=cfg.num_workers,
            target_load=cfg.target_load,
            skill_overlap=cfg.skill_overlap,
            speed_heterogeneity=cfg.speed_heterogeneity,
            max_requests=cfg.max_requests,
        )
        ps_result = solve_ps(loaded.problem)
        if ps_result.status is not SolveStatus.OPTIMAL:
            raise RuntimeError(
                f"LP infeasible for config {cfg.experiment_group}/{cfg.level_label}: "
                f"{ps_result.status}"
            )

        for policy_name in policies:
            trial_metrics: list[SimulationMetrics] = []
            for seed in seeds:
                m = run_single_trial(
                    loaded.problem,
                    loaded.arrivals,
                    policy_name=policy_name,
                    seed=seed,
                    ps_result=ps_result,
                )
                if not m.is_valid:
                    raise RuntimeError(
                        f"Validation failed ({policy_name}, seed={seed}): {m.validation_errors}"
                    )
                trial_metrics.append(m)
                raw_rows.append(
                    {
                        "experiment_group": cfg.experiment_group,
                        "level_label": cfg.level_label,
                        "target_load": cfg.target_load,
                        "skill_overlap": cfg.skill_overlap,
                        "speed_heterogeneity": cfg.speed_heterogeneity,
                        "policy": policy_name,
                        "seed": seed,
                        "lp_z": round(ps_result.z or 0.0, 6),
                        "fair_s": round(m.fair_s, 6),
                        "utilization_spread": round(m.utilization_spread, 6),
                        "jain_fairness_s": round(m.jain_fairness_s, 6),
                        "fair_t": round(m.fair_t, 6),
                        "fair_t_raw_hours": round(m.fair_t_raw, 6),
                        "mean_wait_hours": round(m.mean_wait_overall, 6),
                        "p95_wait_hours": round(m.p95_wait_overall, 6),
                        "runtime_ms": round(m.runtime_seconds * 1000.0, 4),
                    }
                )

            def _mean_std(vals: list[float]) -> tuple[float, float]:
                mean_v = statistics.mean(vals)
                std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return round(mean_v, 6), round(std_v, 6)

            fair_s_m, fair_s_s = _mean_std([x.fair_s for x in trial_metrics])
            fair_t_m, fair_t_s = _mean_std([x.fair_t for x in trial_metrics])
            wait_m, wait_s = _mean_std([x.mean_wait_overall for x in trial_metrics])
            spread_m, spread_s = _mean_std([x.utilization_spread for x in trial_metrics])
            rt_m, rt_s = _mean_std([x.runtime_seconds * 1000.0 for x in trial_metrics])

            summary_rows.append(
                {
                    "experiment_group": cfg.experiment_group,
                    "level_label": cfg.level_label,
                    "target_load": cfg.target_load,
                    "skill_overlap": cfg.skill_overlap,
                    "speed_heterogeneity": cfg.speed_heterogeneity,
                    "policy": policy_name,
                    "num_seeds": len(seeds),
                    "lp_z": round(ps_result.z or 0.0, 6),
                    "fair_s_mean": fair_s_m,
                    "fair_s_std": fair_s_s,
                    "fair_t_mean": fair_t_m,
                    "fair_t_std": fair_t_s,
                    "mean_wait_hours_mean": wait_m,
                    "mean_wait_hours_std": wait_s,
                    "util_spread_mean": spread_m,
                    "util_spread_std": spread_s,
                    "runtime_ms_mean": rt_m,
                    "runtime_ms_std": rt_s,
                }
            )

    raw_csv = out_path / "raw_trials.csv"
    with raw_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_csv = out_path / "summary_metrics.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    meta_json = out_path / "experiment_metadata.json"
    meta_json.write_text(
        json.dumps(
            {
                "dataset": str(csv_path),
                "seeds": list(seeds),
                "policies": list(policies),
                "configs": [asdict(c) for c in grid],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return raw_rows, summary_rows


if __name__ == "__main__":
    _, summary = run_all_experiments()
    print(f"Completed {len(summary)} policy-configuration summaries in results/.")