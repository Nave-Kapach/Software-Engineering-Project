"""Controlled 3x3 experimental matrix comparing SIM-F(PS), GTW, and GWU."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time
from typing import Sequence

import numpy as np
import scipy

from fairtask.data_loaders import LoadedDataset, load_nyc311_dataset
from fairtask.interfaces import AllocationPolicy
from fairtask.metrics import FAIR_S_DEFINITION, SimulationMetrics, compute_metrics
from fairtask.model import PSProblem
from fairtask.optimization import PSResult, SolveStatus, solve_ps
from fairtask.policies import SimFPSPolicy
from fairtask.simulator.simulator import EventSimulator

import importlib.util


def _load_policy_class(filename: str, class_name: str):
    path = Path(__file__).resolve().parent / "policies" / filename
    spec = importlib.util.spec_from_file_location(f"fairtask_policies_{filename[:-3]}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {filename} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


GTWPolicy = _load_policy_class("gtw_policy.py", "GTWPolicy")
GWUPolicy = _load_policy_class("gwu_policy.py", "GWUPolicy")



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
    """Build nine comparison positions (seven unique configurations)."""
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
    *,
    measurement_horizon: float,
) -> SimulationMetrics:
    """Drain one trial; measure FAIR-S within the explicit common [0, H] window."""
    random.seed(seed)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    if policy_name == "SIM-F(PS)":
        resolved_ps = ps_result if ps_result is not None else solve_ps(problem)
        policy: AllocationPolicy = SimFPSPolicy(problem, resolved_ps, np_rng)
    elif policy_name == "GTW":
        policy = GTWPolicy(problem, rng)
    elif policy_name == "GWU":
        policy = GWUPolicy(problem, rng)
    else:
        raise ValueError(f"Unknown policy name: {policy_name}")

    sim = EventSimulator(problem, policy)
    sim.run(list(arrivals))
    elapsed = time.perf_counter() - t0

    metrics = compute_metrics(
        problem,
        sim,
        policy_name=policy_name,
        total_arrivals=len(arrivals),
        measurement_horizon=measurement_horizon,
        runtime_seconds=elapsed,
    )
    errors = []
    if metrics.is_valid:
        expected = Counter((task_id, task_type, arrival_time) for arrival_time, task_id, task_type in arrivals)
        completed = Counter((log.task_id, log.task_type, log.arrival_time) for log in sim.completed_tasks_log)
        if completed != expected:
            errors.append("Completion records do not match accepted arrivals.")
    if sim.events:
        errors.append("Simulation terminated with pending events.")
    for worker_id, state in sim.operator_states.items():
        if state.queue or state.current_task is not None or not state.is_free:
            errors.append(f"Simulation terminated with unfinished state for worker {worker_id}.")
    if errors:
        return replace(metrics, is_valid=False, validation_errors=metrics.validation_errors + tuple(errors))
    return metrics


def _fingerprint(path: Path) -> dict[str, str | None]:
    try:
        return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "error": None}
    except OSError as exc:
        return {"sha256": None, "error": str(exc)}


def _git_metadata(root: Path) -> dict[str, object]:
    head = None
    try:
        def inspect_git(*args: str) -> str:
            return subprocess.run(
                ["git", "--no-optional-locks", "-C", str(root), *args],
                capture_output=True, text=True, check=True, timeout=5,
            ).stdout.strip()

        head = inspect_git("rev-parse", "HEAD")
        dirty = bool(inspect_git("status", "--porcelain", "--untracked-files=normal"))
        return {"head": head, "dirty": dirty, "error": None}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"head": head, "dirty": None, "error": str(exc)}


def _reproducibility_metadata(csv_path: str | Path) -> dict[str, object]:
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    sources = sorted(package.rglob("*.py")) + [root / "pyproject.toml"]
    return {
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "dependencies": {"numpy": np.__version__, "scipy": scipy.__version__},
            "lp_solver": "scipy.optimize.linprog(method='highs')",
        },
        "dataset_fingerprint": _fingerprint(Path(csv_path)),
        "git": _git_metadata(root),
        "source_fingerprints": {
            path.relative_to(root).as_posix(): _fingerprint(path) for path in sources
        },
        "execution_assumptions": {
            "execution_mode": "sequential; service RNG is process-global",
            "service_sampling": "random.seed(seed) per trial; random.expovariate(assigned service rate)",
            "routing": "SIM-F(PS): numpy.random.default_rng(seed); GTW/GWU: deterministic selection",
            "pairing": "same problem, arrival trace and seed across policies; draws follow service-start order, not keyed by request ID",
            "runtime_scope": "policy construction and simulation only; excludes loading, shared LP solve, metrics and metadata",
            "measurement": "drain all tasks; FAIR-S uses [0,H]; FAIR-T uses full completed logs",
            "invalid_results": "abort before aggregation/export; do not omit or average invalid trials",
            "dataset_provenance": "exact sample extraction query and acquisition history are unverified",
            "snapshot_scope": "hashes cover on-disk imported package Python files and pyproject.toml; dirty HEAD is not a full snapshot",
            "source_consistency": "start a fresh Python process; do not edit sources/data during execution; hashes do not archive file contents",
            "replay_limit": "versions and PS probabilities identify this run; cross-version/platform bitwise replay is not guaranteed",
        },
    }


def _configuration_reproducibility(loaded: LoadedDataset, result: PSResult) -> dict[str, object]:
    problem = loaded.problem
    edges = sorted(problem.qualifications)
    rate_sets = {
        worker: {rate for (w, _), rate in problem.service_rates.items() if w == worker}
        for worker in problem.workers
    }
    # The current loader gives each worker one speed across its qualified types.
    # For other models, a single global-capacity/speed ratio may be undefined.
    worker_rates = [next(iter(rates)) for rates in rate_sets.values()] if all(
        len(rates) == 1 for rates in rate_sets.values()
    ) else None
    probabilities = getattr(result, "probabilities", None)
    trace = json.dumps(loaded.arrivals, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return {
        "effective": {
            "num_requests": len(loaded.arrivals),
            "num_workers": len(problem.workers),
            "num_task_types": len(problem.task_types),
            "workers": list(problem.workers), "task_types": list(problem.task_types),
            "qualification_edges": [list(edge) for edge in edges],
            "qualification_density": len(edges) / (len(problem.workers) * len(problem.task_types)),
            "skills_per_worker": {worker: sum(w == worker for w, _ in edges) for worker in problem.workers},
            "arrival_rates": dict(problem.arrival_rates),
            "service_rates": [
                {"worker_id": w, "task_type": t, "rate": problem.service_rates[w, t]} for w, t in edges
            ],
            "global_load": sum(problem.arrival_rates.values()) / sum(worker_rates) if worker_rates else None,
            "speed_ratio": max(worker_rates) / min(worker_rates) if worker_rates else None,
            "arrival_trace_sha256": hashlib.sha256(trace.encode("utf-8")).hexdigest(),
        },
        "ps_solution": {
            "status": result.status.value, "objective_z": result.z,
            "probabilities": [
                {"worker_id": w, "task_type": t, "probability": probability}
                for (w, t), probability in sorted(probabilities.items())
            ] if probabilities is not None else None,
            "workloads": dict(result.workloads) if getattr(result, "workloads", None) is not None else None,
            "stability_margin": getattr(result, "stability_margin", None),
            "strictly_stable": getattr(result, "strictly_stable", None),
            "validation_tolerance": getattr(result, "validation_tolerance", None),
        },
    }


def run_all_experiments(
    csv_path: str | Path = "data/nyc_311_sample.csv",
    output_dir: str | Path = "results",
    seeds: Sequence[int] = tuple(range(100, 110)),
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Execute the full 3x3 experimental matrix across 10 seeds and export CSVs."""
    seeds = tuple(seeds)
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0 for seed in seeds):
        raise ValueError("seeds must contain nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique; repeated seeds are not independent trials")
    seeds = tuple(int(seed) for seed in seeds)
    reproducibility = _reproducibility_metadata(csv_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    policies = ("SIM-F(PS)", "GTW", "GWU")
    grid = build_default_experiment_grid()
    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    config_metadata: list[dict[str, object]] = []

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
        # Resolve once per configuration, independently of policy, seed or drain.
        measurement_metadata = {
            "measurement_start": 0.0,
            "measurement_end": loaded.horizon_hours,
            "measurement_duration": loaded.horizon_hours,
            "time_unit": loaded.problem.time_unit,
            "fair_s_definition": FAIR_S_DEFINITION,
        }
        ps_result = solve_ps(loaded.problem)
        if ps_result.status is not SolveStatus.OPTIMAL:
            raise RuntimeError(
                f"LP infeasible for config {cfg.experiment_group}/{cfg.level_label}: "
                f"{ps_result.status}"
            )
        config_metadata.append({
            **asdict(cfg), **measurement_metadata,
            **_configuration_reproducibility(loaded, ps_result),
        })

        for policy_name in policies:
            trial_metrics: list[SimulationMetrics] = []
            for seed in seeds:
                m = run_single_trial(
                    loaded.problem,
                    loaded.arrivals,
                    policy_name=policy_name,
                    seed=seed,
                    ps_result=ps_result,
                    measurement_horizon=loaded.horizon_hours,
                )
                if not m.is_valid:
                    raise RuntimeError(
                        f"Validation failed ({policy_name}, seed={seed}): {m.validation_errors}"
                    )
                nonfinite = [name for name in (
                    "total_time", "fair_s", "utilization_spread", "jain_fairness_s",
                    "fair_t", "fair_t_raw", "mean_wait_overall", "p95_wait_overall", "runtime_seconds",
                ) if not math.isfinite(getattr(m, name))]
                if nonfinite:
                    raise RuntimeError(
                        f"Validation failed ({policy_name}, seed={seed}): non-finite metrics: {nonfinite}"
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
                        **measurement_metadata,
                        "total_time": m.total_time,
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
            total_time_m, total_time_s = _mean_std([x.total_time for x in trial_metrics])

            summary_rows.append(
                {
                    "experiment_group": cfg.experiment_group,
                    "level_label": cfg.level_label,
                    "target_load": cfg.target_load,
                    "skill_overlap": cfg.skill_overlap,
                    "speed_heterogeneity": cfg.speed_heterogeneity,
                    "policy": policy_name,
                    "num_seeds": len(seeds),
                    **measurement_metadata,
                    "total_time_mean": total_time_m,
                    "total_time_std": total_time_s,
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
                "fair_s_definition": FAIR_S_DEFINITION,
                "measurement_window_source": "LoadedDataset.horizon_hours",
                "total_time_definition": "Full simulation completion time, including queue drain",
                "configs": config_metadata,
                **reproducibility,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return raw_rows, summary_rows


if __name__ == "__main__":
    _, summary = run_all_experiments()
    print(f"Completed {len(summary)} policy-configuration summaries in results/.")
