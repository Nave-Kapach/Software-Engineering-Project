# Shared interfaces

## Static input (member C -> member A/B)

`fairtask.PSProblem(workers, task_types, arrival_rates, service_rates,
qualifications, time_unit="hour")`:

| Field | Contract |
| --- | --- |
| workers/task_types | Ordered, unique, nonempty string IDs; namespaces may overlap |
| arrival_rates | Mapping task ID -> positive finite rate, exact type coverage |
| qualifications | frozenset of (worker ID, task ID) edges |
| service_rates | Mapping edge -> positive finite rate, keys exactly E |
| time_unit | Shared unit label; no implicit conversion |

Input data is defensively copied and exposed read-only. Nonedges must not have
a service-rate entry. Converters/loaders belong to C; no CSV/JSON schema is
imposed yet. A positive-rate type without an edge is allowed as an infeasible LP.

## LP output (member A -> member B/C)

`solve_ps(problem, *, validation_tolerance=1e-7) -> PSResult` calls SciPy HiGHS.

- `status`: SolveStatus enum: optimal, infeasible, limit_reached, unbounded,
  solver_error; `message` and `solver_status` retain solver diagnostics.
- `probabilities[(worker, task_type)]`: full Cartesian mapping, including zero
  on nonedges, read-only. For each type, sum over workers is 1 within tolerance.
- `workloads[worker]`: independently recomputed sum lambda*x/mu.
- `z`: minimized maximum workload; `stability_margin`: 1-max(workloads).
- `strictly_stable`: margin exceeds validation tolerance; no effect on LP bounds.
- On failure: probabilities/workloads are empty and numeric outputs are None.
  Do not invent a fallback policy after an infeasible result.
- Malformed input raises ValueError; legitimate infeasibility returns a status.

Member B should check OPTIMAL, then read the probabilities for the arriving type.
The solver does not select a worker, sample randomness or mutate runtime state.
Pass/store the result rather than importing any private matrix construction.
Member C can use workloads as static predictions, not as measured simulation
FAIR-S for SIM-F. Save solver/library versions, input and full x for reproducibility.

## Allocation decision (future contract; no policy implementation)

`fairtask.interfaces` provides frozen records and an AllocationPolicy Protocol:

- AllocationRequest(request_id, task_type, arrival_time).
- OperatorSnapshot(worker_id, is_free, busy_time, queued_task_types,
  current_task_type, elapsed_service). Queue excludes current service;
  busy_time is actual busy time observed up to now. No future durations exposed.
- AllocationContext(now, operators), all in the static model's time unit.
- `choose_worker(request, context) -> str`: return one qualified worker ID.

Policy instances will bind PSProblem, optional PSResult and an injected RNG at
construction. Member B owns construction and validation of consistent snapshots
(one per worker), applies the decision and manages the FIFO queues. Runtime
protocols are not a simulator and do not validate or execute decisions themselves.
The next SIM-F task must settle zero probability mass on free qualified workers.
