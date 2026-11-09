"""SIM-F(PS), Algorithm 2, with the team's explicit zero-mass completion."""

from collections.abc import Mapping
from math import fsum, isfinite
from numbers import Real

import numpy as np

from .interfaces import AllocationContext, AllocationRequest, OperatorSnapshot
from .model import PSProblem
from .optimization import PSResult, SolveStatus


class SimFPSPolicy:
    """Bind static PS probabilities and an injected NumPy Generator.

    Only worker IDs and current is_free flags affect routing. The simulator owns
    queues, service times and applying the returned worker ID. Malformed data
    raises ValueError; a valid request is always assigned, even if all are busy.
    """

    def __init__(self, problem: PSProblem, result: PSResult,
                 rng: np.random.Generator, *, validation_tolerance: float = 1e-7):
        if not isinstance(problem, PSProblem):
            raise ValueError("problem must be a PSProblem")
        if not isinstance(result, PSResult) or result.status != SolveStatus.OPTIMAL:
            raise ValueError("SIM-F requires an optimal PSResult")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a numpy.random.Generator")
        if (isinstance(validation_tolerance, bool)
                or not isinstance(validation_tolerance, Real)
                or not isfinite(validation_tolerance)
                or not 0 < validation_tolerance < 1e-2):
            raise ValueError("validation_tolerance must be finite and between 0 and 0.01")
        expected = {(i, j) for i in problem.workers for j in problem.task_types}
        if not isinstance(result.probabilities, Mapping) or set(result.probabilities) != expected:
            raise ValueError("probabilities must cover exactly all worker/type pairs")
        # Copy into private arrays: later caller mutations cannot change a policy.
        self._columns: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
        for j in problem.task_types:
            workers, weights = [], []
            column = []
            for i in problem.workers:
                p = result.probabilities[i, j]
                if (isinstance(p, bool) or not isinstance(p, Real)
                        or not isfinite(p) or not 0 <= p <= 1):
                    raise ValueError(f"invalid probability for {(i, j)}: {p!r}")
                p = float(p)
                if (i, j) not in problem.qualifications and p != 0:
                    raise ValueError(f"positive probability on unqualified edge {(i, j)}")
                column.append(p)
                if p > 0:
                    workers.append(i)
                    weights.append(p)
            if not workers or abs(fsum(column) - 1) > validation_tolerance:
                raise ValueError(f"probabilities for type {j} must sum to 1")
            array = np.asarray(weights, dtype=float)
            array.setflags(write=False)
            self._columns[j] = (tuple(workers), array)
        self._workers = frozenset(problem.workers)
        self._rng = rng

    def choose_worker(self, request: AllocationRequest, context: AllocationContext) -> str:
        """Prefer free qualified workers with x>0; otherwise sample original x.

        In particular, free workers with x=0 do not prevent fallback to a busy
        worker. That is our explicit completion of the undefined zero-mass case.
        """
        if not isinstance(request, AllocationRequest) or request.task_type not in self._columns:
            raise ValueError("request must have a known task type")
        if not isinstance(request.request_id, str) or not request.request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(context, AllocationContext):
            raise ValueError("context must be an AllocationContext")
        for label, value in (("arrival_time", request.arrival_time), ("now", context.now)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value) or value < 0):
                raise ValueError(f"{label} must be finite and nonnegative")
        if request.arrival_time > context.now:
            raise ValueError("request cannot arrive in the future")
        free = set()
        seen = set()
        for snapshot in context.operators:
            if not isinstance(snapshot, OperatorSnapshot):
                raise ValueError("context must contain OperatorSnapshot records")
            if snapshot.worker_id not in self._workers or snapshot.worker_id in seen:
                raise ValueError("context has an unknown or duplicate worker")
            if not isinstance(snapshot.is_free, bool):
                raise ValueError("is_free must be a bool")
            seen.add(snapshot.worker_id)
            if snapshot.is_free:
                free.add(snapshot.worker_id)
        if seen != self._workers:
            raise ValueError("context must contain exactly one snapshot per worker")
        workers, weights = self._columns[request.task_type]
        candidates = [k for k, worker in enumerate(workers) if worker in free]
        if not candidates:
            candidates = list(range(len(workers)))
        chosen_weights = weights[candidates]
        # Scaling also preserves tiny positive free mass (no epsilon cutoff).
        scaled = chosen_weights / np.max(chosen_weights)
        probabilities = scaled / np.sum(scaled, dtype=float)
        index = int(self._rng.choice(len(candidates), p=probabilities))
        return workers[candidates[index]]
