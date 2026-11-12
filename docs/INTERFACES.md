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

## Allocation decision (SIM-F implemented; simulator remains separate)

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

## SIM-F(PS) (member A -> member B)

`from fairtask import SimFPSPolicy`

`SimFPSPolicy(problem, result, rng, *, validation_tolerance=1e-7)` binds an optimal
PSResult and an explicit `numpy.random.Generator`. Create one per policy/run and
reuse it across arrivals; do not reset its seed on each request. It copies the
probability columns and validates exact worker/type coverage, finite [0,1]
probabilities, sums within absolute tolerance and zero mass on unqualified edges.
It consumes the supplied PS probabilities; it does not rerun the LP or certify
that a manually constructed result is optimal for a different problem.

```python
result = solve_ps(problem)
policy = SimFPSPolicy(problem, result, numpy.random.default_rng(42))
worker_id = policy.choose_worker(request, context)
```

Pass a known task type, a nonempty request ID, finite nonnegative arrival_time
and now with arrival_time <= now, and exactly one snapshot per worker. is_free
must be a Python bool. Member B supplies authoritative availability: queued
work must not be reported as free. The policy validates IDs, coverage, flags and
times, but does not infer availability from elapsed/expected service durations.
The explicitly validated fields above raise ValueError; valid requests return a
qualified ID. Dataclass annotations do not coerce arbitrary inputs: callers must
provide the documented container/ID types. Out-of-contract containers such as
operators=None can raise TypeError before field validation.

The policy normalizes positive x on free qualified workers. If that support is
empty, it samples from the original PS column over all positive-probability
qualified workers, including busy ones. This is our approved completion of
Algorithm 2's undefined zero-mass case. A qualified free worker with x=0 can
remain unused. Every strictly positive probability, however small, is retained;
validation tolerance is not a cutoff. Near-unit column sums are normalized only
for sampling; the input PSResult is never modified.

Only IDs and is_free influence worker selection. Queues, busy-time totals and
current-service data are not inspected or changed; no future events or durations
are passed. Member B applies the returned assignment to its queue. No rejection
sentinel is returned. Preserve worker ordering and RNG state for replay. Reversed
snapshot order does not change sampling order. Seed replay is validated for the
recorded NumPy version, not promised across all future RNG implementations.

Run `python examples/manual_simf.py` for a PS -> policy example with mocked state.
