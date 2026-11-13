"""Real-world data loader for FairTask using NYC 311 Service Requests."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from fairtask.model import PSProblem


@dataclass(frozen=True)
class LoadedDataset:
    """Real trace arrivals paired with a calibrated PSProblem."""

    problem: PSProblem
    arrivals: tuple[tuple[float, str, str], ...]
    source_name: str
    horizon_hours: float


def _parse_iso_timestamp(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    return datetime.fromisoformat(cleaned)


def load_nyc311_dataset(
    csv_path: str | Path,
    *,
    top_k_types: int = 4,
    num_workers: int = 6,
    target_load: float = 0.75,
    skill_overlap: float = 0.6,
    speed_heterogeneity: float = 1.5,
    max_requests: int | None = 500,
) -> LoadedDataset:
    """Load NYC 311 CSV rows and build a calibrated PSProblem + arrival stream.

    Parameters
    ----------
    csv_path:
        Path to NYC 311 CSV containing ``unique_key``, ``created_date``,
        and ``complaint_type`` columns.
    top_k_types:
        Keep the K most frequent complaint types (ensures lambda_j > 0).
    num_workers:
        Number of human operators (service providers).
    target_load:
        Target global demand-to-capacity ratio rho in (0, 1).
    skill_overlap:
        Fraction in (0, 1] of task types each worker is qualified to handle.
        Guaranteed at least 1 qualified worker per task type.
    speed_heterogeneity:
        Ratio (>= 1.0) between fastest and slowest operator service rates.
    max_requests:
        Optional cap on chronological requests loaded from the file.
    """
    if top_k_types < 1:
        raise ValueError("top_k_types must be >= 1")
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if not (0.0 < target_load < 1.5):
        raise ValueError("target_load must be positive")
    if not (0.0 < skill_overlap <= 1.0):
        raise ValueError("skill_overlap must be in (0, 1]")
    if speed_heterogeneity < 1.0:
        raise ValueError("speed_heterogeneity must be >= 1.0")

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw_rows: list[tuple[datetime, str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty or missing headers.")
        lower_map = {col.strip().lower(): col for col in reader.fieldnames}
        key_col = lower_map.get("unique_key")
        created_col = lower_map.get("created_date")
        type_col = lower_map.get("complaint_type")
        if not created_col or not type_col:
            raise ValueError(
                "CSV must contain 'created_date' and 'complaint_type' columns."
            )

        for idx, row in enumerate(reader):
            raw_time = (row.get(created_col) or "").strip()
            raw_type = (row.get(type_col) or "").strip()
            if not raw_time or not raw_type:
                continue
            req_id = (row.get(key_col) or f"nyc311_{idx}").strip()
            try:
                dt = _parse_iso_timestamp(raw_time)
            except ValueError:
                continue
            raw_rows.append((dt, req_id, raw_type))

    if not raw_rows:
        raise ValueError("No valid timestamped rows parsed from dataset.")

    # Sort chronologically and select top-K active complaint types
    raw_rows.sort(key=lambda r: r[0])
    counts: dict[str, int] = {}
    for _, _, t_type in raw_rows:
        counts[t_type] = counts.get(t_type, 0) + 1

    selected_types = tuple(
        t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k_types]
    )
    selected_set = set(selected_types)

    filtered = [r for r in raw_rows if r[2] in selected_set]
    if max_requests is not None:
        filtered = filtered[:max_requests]
    if len(filtered) < 2:
        raise ValueError("Need at least 2 filtered requests to establish a time horizon.")

    t0 = filtered[0][0]
    arrivals: list[tuple[float, str, str]] = []
    type_counts: dict[str, int] = {t: 0 for t in selected_types}

    for dt, req_id, t_type in filtered:
        offset_hours = (dt - t0).total_seconds() / 3600.0
        arrivals.append((offset_hours, req_id, t_type))
        type_counts[t_type] += 1

    # Remove any type that dropped to zero after max_requests truncation
    active_types = tuple(t for t in selected_types if type_counts[t] > 0)
    arrivals = [a for a in arrivals if a[2] in set(active_types)]

    horizon_hours = max(arrivals[-1][0], 1e-3)
    arrival_rates = {
        t: type_counts[t] / horizon_hours for t in active_types
    }
    total_arrival_rate = sum(arrival_rates.values())

    workers = tuple(f"op_{i + 1}" for i in range(num_workers))

    # Build deterministic bipartite qualification graph with guaranteed coverage
    edges: set[tuple[str, str]] = set()
    skills_per_worker = max(1, round(skill_overlap * len(active_types)))
    for w_idx, worker in enumerate(workers):
        for offset in range(skills_per_worker):
            t_type = active_types[(w_idx + offset) % len(active_types)]
            edges.add((worker, t_type))

    # Guarantee every active task type has at least one qualified operator
    for t_idx, t_type in enumerate(active_types):
        if not any((w, t_type) in edges for w in workers):
            edges.add((workers[t_idx % num_workers], t_type))

    # Assign heterogeneous operator speeds calibrated to target_load
    if num_workers == 1 or speed_heterogeneity == 1.0:
        speed_factors = [1.0 for _ in range(num_workers)]
    else:
        speed_factors = [
            1.0 + (speed_heterogeneity - 1.0) * (i / (num_workers - 1))
            for i in range(num_workers)
        ]

    mean_factor = sum(speed_factors) / num_workers
    base_rate = total_arrival_rate / (num_workers * mean_factor * target_load)

    service_rates: dict[tuple[str, str], float] = {}
    for w_idx, worker in enumerate(workers):
        for t_type in active_types:
            if (worker, t_type) in edges:
                service_rates[(worker, t_type)] = base_rate * speed_factors[w_idx]

    problem = PSProblem(
        workers=workers,
        task_types=active_types,
        arrival_rates=arrival_rates,
        service_rates=service_rates,
        qualifications=frozenset(edges),
        time_unit="hour",
    )

    return LoadedDataset(
        problem=problem,
        arrivals=tuple(arrivals),
        source_name=path.name,
        horizon_hours=horizon_hours,
    )