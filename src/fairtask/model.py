"""Validated static model, using explicit rates rather than service durations."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Mapping

Edge = tuple[str, str]  # (worker_id, task_type_id)


def _positive_rate(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite positive number")
    rate = float(value)
    if not isfinite(rate) or rate <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return rate


@dataclass(frozen=True)
class PSProblem:
    """Paper PS input. Every rate uses the same declared time unit.

    Missing qualification edges are forbidden assignments. An uncovered type
    is a validly formed but infeasible problem, not a malformed input.
    """

    workers: tuple[str, ...]
    task_types: tuple[str, ...]
    arrival_rates: Mapping[str, float]
    service_rates: Mapping[Edge, float]
    qualifications: frozenset[Edge]
    time_unit: str = "hour"

    def __post_init__(self) -> None:
        for name in ("workers", "task_types"):
            original = getattr(self, name)
            if isinstance(original, str):
                raise ValueError(f"{name} must be a sequence of IDs")
            ids = tuple(original)
            if not ids or any(not isinstance(x, str) or not x.strip() for x in ids):
                raise ValueError(f"{name} must contain nonempty string IDs")
            if len(set(ids)) != len(ids):
                raise ValueError(f"{name} contains duplicate IDs")
            object.__setattr__(self, name, ids)
        if not isinstance(self.time_unit, str) or not self.time_unit.strip():
            raise ValueError("time_unit must be a nonempty string")
        try:
            edges = frozenset(self.qualifications)
            arrivals = dict(self.arrival_rates)
            services = dict(self.service_rates)
        except (TypeError, ValueError) as exc:
            raise ValueError("rates must be mappings and qualifications must be edges") from exc
        for edge in edges:
            if (not isinstance(edge, tuple) or len(edge) != 2
                    or edge[0] not in self.workers or edge[1] not in self.task_types):
                raise ValueError(f"unknown or malformed qualification edge: {edge!r}")
        if set(arrivals) != set(self.task_types):
            raise ValueError("arrival_rates keys must exactly match task_types")
        if set(services) != edges:
            raise ValueError("service_rates keys must exactly match qualifications")
        arrivals = {j: _positive_rate(v, f"arrival rate {j}") for j, v in arrivals.items()}
        services = {e: _positive_rate(v, f"service rate {e}") for e, v in services.items()}
        object.__setattr__(self, "qualifications", edges)
        object.__setattr__(self, "arrival_rates", MappingProxyType(arrivals))
        object.__setattr__(self, "service_rates", MappingProxyType(services))
