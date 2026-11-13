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
  busy_time contains service time of completed tasks; elapsed_service is time
  already spent on the currently active task. GWU adds them when the worker is
  busy with a current task. No future service duration is exposed or counted.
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

## Measured simulation metrics (member B/C)

`compute_metrics(problem, sim, *, policy_name, total_arrivals,
measurement_horizon, runtime_seconds=0.0) -> SimulationMetrics` requires an
explicit finite horizon H in the model's time unit. Pass
`measurement_horizon=loaded.horizon_hours` for every policy and seed in the same
configuration. `run_single_trial` requires the same keyword and forwards it.
There is no implicit full-drain measurement mode.

Run the simulator to completion first. For each worker, sum completed service
interval overlaps `max(0, min(end, H) - max(start, 0))`, then divide by H.
`worker_utilizations`, `fair_s`, `utilization_spread` and `jain_fairness_s` all use
this vector. Do not use the full `busy_time_total` as the window numerator.
Utilization above `1 + 1e-9` marks the run invalid rather than clipping the value.

H must be positive for a nonempty run. H=0 is allowed only with no arrivals and
no completed tasks; utilization, FAIR-S and spread are zero. Jain is 1 for an
all-zero utilization vector. Negative/non-finite H raises `ValueError` even for
empty runs. The horizon never truncates scheduling, logs or FAIR-T.

`total_time` retains `sim.clock` (full completion including drain). Separate
`measurement_start=0`, `measurement_end=H`, `measurement_duration=H` and
`fair_s_definition` fields identify the FAIR-S measurement. Experiment CSVs and
configuration JSON record these fields and `time_unit`. Existing results lacking
them remain historical full-drain outputs, not updated measurements.

Completed logs are validated across the full timeline for nonempty unique task
IDs, known worker/type IDs, qualifications, finite nonnegative timestamps,
causality and per-worker service overlap (including after H). Adjacent intervals
and zero-duration services are accepted. The absolute timing tolerance is
`1e-12` model time units for ordering, overlap and clock comparisons; negative
and non-finite timestamps are always invalid. The clock must be finite,
nonnegative and not earlier than the latest completion beyond that tolerance.
Both missing and excess completions invalidate the run.

Invalid logs/count mismatches/clock retain the result contract:
`is_valid=False` with `validation_errors`. Unsafe log timestamps or unknown or
unqualified assignment keys yield `NaN` for all fairness/wait metrics, instead
of `KeyError` or silently omitting rows. Other invalid runs can retain diagnostic
numeric metrics, which must not be averaged. `total_arrivals` must be a
nonnegative integer (not bool); malformed counts raise `ValueError`.
Inputs are not repaired. These checks do not inspect simulator queues/final
worker state or change input handling, scheduling or allocation policies.

## Experiment reproducibility metadata

`run_all_experiments` preserves the existing `dataset`, `seeds`, `policies`,
measurement fields, definitions and `configs` entries. Additions to
`experiment_metadata.json` are additive; CSV columns are unchanged.

| Field | Production and meaning |
| --- | --- |
| `environment` | Python version/implementation and platform from `platform`; imported NumPy/SciPy versions; SciPy/HiGHS solver method |
| `dataset_fingerprint` | SHA-256 of the original file bytes, before parsing; `error` explains an unavailable hash |
| `git` | HEAD and dirty status, including untracked files, captured with read-only Git and optional locks disabled |
| `source_fingerprints` | SHA-256 per imported package `.py` file and project `pyproject.toml`, with project-relative paths |
| `execution_assumptions` | Sequential execution, global service RNG, paired seeds, runtime scope, measurement/validation rules and replay/provenance limits |
| `configs[].effective` | Actual request/worker/type counts and ordered IDs; qualification edges/density and skill counts; arrival/service rates; global load and speed ratio where defined; selected arrival-trace SHA-256 |
| `configs[].ps_solution` | LP status, full-precision objective z, available probabilities/workloads, stability diagnostics and validation tolerance |

The source and Git snapshot is collected once before trials and before creating
the output directory. It describes files on disk, not already-imported bytecode;
use a fresh process and do not edit sources or data during execution. Hash scope
covers the runtime package and `pyproject.toml`, not tests, documentation, the
interpreter binary or all native-library binaries. Git failure is nonfatal:
unknown HEAD/dirty values are `null`, with an error; a dirty HEAD is never claimed
to identify all local changes. Retain the source files alongside the recorded
environment to support future replay. Separate HiGHS build information is not
captured beyond the SciPy version and solver method.

Qualification and service-rate records use explicit worker/type fields rather
than tuple-valued JSON keys. PS probabilities include the full matrix supplied
by the solver, including zero nonedges, in records with `worker_id`, `task_type`
and `probability`. They identify the base PS distribution; SIM-F still conditions
its draws on current availability according to its existing rules. Missing solver
fields are `null` rather than fabricated. The metadata does not import or replay
a saved LP solution automatically.

Effective global load and speed ratio use one rate per worker, as generated by
the current loader. They are `null` for models where a worker has different rates
across types or no such single rate. The exact rates and edges remain available.
The arrival-trace digest uses UTF-8 JSON of the ordered arrival tuples, with
`ensure_ascii=False` and separators `(',', ':')`, independently of CSV formatting.

Metadata identifies the bundled dataset bytes; it does not authenticate the
unverified sample extraction query or acquisition history. See the README for
the proxy-workload interpretation and documented preprocessing.

Experiment-boundary validation additionally matches completion IDs/types/arrival
times to accepted arrivals and checks empty events/queues with no active service.
The batch runner rejects duplicate/invalid seeds and aborts on invalid results
or non-finite scalar output metrics before aggregation/export. These checks do
not change policy formulas, scheduling, metric definitions or the experiment grid.
