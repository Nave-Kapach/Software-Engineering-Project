"""Integration contracts only. Member B owns runtime state and policies."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class AllocationRequest:
    request_id: str
    task_type: str
    arrival_time: float


@dataclass(frozen=True)
class OperatorSnapshot:
    worker_id: str
    is_free: bool
    busy_time: float
    queued_task_types: tuple[str, ...] = ()  # excludes current service
    current_task_type: str | None = None
    elapsed_service: float = 0.0


@dataclass(frozen=True)
class AllocationContext:
    now: float
    operators: tuple[OperatorSnapshot, ...]


class AllocationPolicy(Protocol):
    """A bound policy receives static PSProblem/result/RNG at construction.

    choose_worker returns one qualified worker ID, never a rejection sentinel.
    It may not inspect the simulator's future events or sampled service times.
    """

    def choose_worker(self, request: AllocationRequest, context: AllocationContext) -> str: ...
