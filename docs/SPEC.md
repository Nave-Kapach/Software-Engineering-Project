# FairTask model and scope

Authoritative source: [paper, section 2.3, equations (10)-(13)](https://arxiv.org/html/2407.00032v1#S2.SS3).
PS minimizes maximum worker utilization. PT is the separate waiting-time problem.

- I: reusable, single-capacity operators; J: task types; E: qualifications.
- Arrival rates lambda_j > 0; service rates mu_ij > 0 on E.
- All rates use the same declared unit; mean service duration is 1/mu_ij.
- x_ij is the probability of assigning type j to worker i, not the reverse.
- Every arrival must be assigned to a qualified worker; busy workers have queues.

The exact implemented LP, with auxiliary variable z, is:

```text
min z
sum_i:(i,j) in E x_ij = 1                   for every type j
rho_i = sum_j:(i,j) in E lambda_j*x_ij/mu_ij
rho_i <= z                                 for every worker i
rho_i <= 1                                 for every worker i
0 <= x_ij <= 1                              on E
z >= 0
```

There is no 0.99 cap, secondary objective, or silent relaxation. Qualification
edges alone create LP variables; exported nonedges have probability exactly zero.
An uncovered positive-rate type is infeasible. Total spare capacity does not rule
out a local qualification bottleneck. Malformed inputs raise ValueError.

The paper assumes Poisson arrivals and exponential services for its displayed
queueing formulas. The LP only consumes their rates; this module samples nothing.
Zero arrivals are rejected to follow the paper's strictly positive-rate input;
remove inactive types before constructing this model. Empty worker/type sets are
invalid; an empty edge set is accepted and returns infeasible.

The solver-output validation tolerance (default 1e-7) does not change LP bounds.
Strict stationarity needs rho < 1. `strictly_stable` conservatively requires
`1 - max(rho) > validation_tolerance`; borderline values therefore do not certify
stability. This is a diagnostic, not a proof for a future state-dependent SIM-F.
Different optimal x matrices may share z; do not require a unique x in general.

Future simulator contract: FIFO, no preemption/migration, observable history only,
and a documented tie order for simultaneous events. These assumptions must be
confirmed with member B before runtime integration; none is implemented here.
SIM-F is implemented as a decision component; queue operations remain member B's.

## SIM-F(PS), Algorithm 2

Source: [paper, Algorithm 2](https://arxiv.org/html/2407.00032v1#S4.SS1).
After solving PS offline, for an arriving type j form the set of currently free,
qualified workers with x_ij > 0. If nonempty, choose i with probability
x_ij / sum_free x_ij. Otherwise sample the original PS column.

The last rule explicitly completes the undefined case where free workers exist
but carry zero probability mass. It was approved in member A task 2; it does not
switch to uniform routing on zero-mass free workers. There is no epsilon cutoff
on positive probabilities. Validation tolerance allows roundoff in column sums,
not negative probabilities or positive mass on an unqualified edge.

Availability comes from current snapshots, not expected service completion times.
The component returns an ID, never rejects a valid request, and never manages
queues. Fallback may select a busy worker, which the simulator must queue.
No future information is used. Malformed probabilities or snapshots are errors.
An injected RNG provides reproducible decisions without global random state.

PS is unchanged. Its static workload predictions and approximation results must
not be treated as guarantees for this state-dependent heuristic. The simulator
and measured fairness remain separate components.

FAIR-S is max worker utilization; FAIR-T is max over types of expected relative
waiting, not max individual wait. The metrics are implemented in `fairtask.metrics`
and belong to member C.

### FAIR-S measurement window

All policies and seeds in one experimental configuration use the same explicit
window `[0, H]`, where `H = loaded.horizon_hours`. The loader normalizes the first
arrival to zero and sets this horizon to the last arrival offset, with its
existing minimum of `0.001` hours. This measurement convention is an engineering
choice for comparing policies; it does not change the static PS objective.

After the simulator has drained every task, use the completed service intervals:

```text
busy_i = sum over tasks served by i:
         max(0, min(end_service_time, H) - max(start_service_time, 0))
utilization_i = busy_i / H
FAIR-S = max_i utilization_i
utilization_spread = max_i utilization_i - min_i utilization_i
jain_fairness_s = (sum_i utilization_i)^2 / (n * sum_i utilization_i^2)
```

Services ending after H contribute only their overlap; services starting at or
after H contribute zero. Queue waiting time is not busy time. Spread and Jain
use exactly the same window-based utilization vector, including idle operators.
Valid non-overlapping services yield utilization at most 1 within floating-point
tolerance. A measured utilization above `1 + 1e-9` invalidates the run; it is not
silently clamped. `math.fsum` limits accumulation error.

`measurement_horizon` is required by both `compute_metrics` and `run_single_trial`;
there is no fallback to the completion clock. Non-finite or negative horizons
raise `ValueError`, even for empty runs. Zero is accepted only when both the
arrival count and completed log are empty. That case has zero utilizations,
FAIR-S and spread, and Jain fairness 1 by convention. Empty runs with positive H
use the same values; Jain is also 1 whenever all window utilizations are zero.

Completed-log validation is independent of this window. It checks nonempty
unique task IDs, known workers/types, qualifications, finite nonnegative
timestamps, arrival/start/end ordering and non-overlapping services per worker
across the full simulation timeline, including after H. Adjacent services are
accepted; zero-duration services occupy no interval. Ordering, overlap and the
final-clock comparison use an absolute tolerance of `1e-12` model time units.
Negative timestamps, even within that tolerance of zero, are flagged, not fixed.
The clock must be finite and nonnegative and cannot precede the latest completion
beyond the tolerance. Missing and excess completions both invalidate the run.

`validate_simulation_logs` returns diagnostics. `compute_metrics` preserves the
`SimulationMetrics` result with `is_valid=False` and `validation_errors` for
invalid logs/count mismatches/clock. Non-finite or nonnumeric log timestamps and
unknown/unqualified assignment keys make all fairness/wait metrics undefined
(`NaN`), without dropping records or performing unsafe dictionary lookups.
For other invalid runs, finite diagnostic calculations remain available; they
must not be treated as valid measurements. Original values and signed count
differences are retained rather than silently clamped. A malformed
`total_arrivals` (not a nonnegative integer, including booleans) raises
`ValueError`, like a malformed measurement horizon. No simulator input or final
queue/state validation is performed by these checks.

`SimulationMetrics.total_time` remains the full simulation completion time
(`sim.clock`), including queue drain. `measurement_start`, `measurement_end`,
`measurement_duration` and `fair_s_definition` describe the separate FAIR-S
measurement. All times use `problem.time_unit`. FAIR-T, raw wait statistics,
completion validation, scheduling and allocation decisions still cover the
full drained run and are unchanged by H.

Future experiment exports record the window fields, time unit and FAIR-S formula
in raw and summary CSV rows and in each configuration's JSON metadata. Raw
`total_time` and summary `total_time_mean`/`total_time_std` describe completion,
not measurement duration. The JSON records the horizon source and definition.
Existing CSVs and plots in `results/` are historical outputs from before these
integration fixes; they have not been regenerated and must not be described as
fixed-window measurements. Missing window metadata identifies the legacy format.

For completed-task logs, estimate FAIR-T by computing each task's
`(start_service_time - arrival_time) * service_rates[(worker_id, task_type)]`,
averaging those normalized waits within each task type, then taking the maximum
over types. Averaging worker rates before multiplication is not equivalent.
Raw mean waits, raw maximum type mean wait and wait percentiles remain in the
model's time unit; normalized FAIR-T is dimensionless.

GWU uses only observed busy time at the decision: completed `busy_time` plus
`elapsed_service` when a worker is not free and has a current task. It does not
include unobserved remaining service or queued future work. Simulator event
processing and scheduling are unchanged by this accounting rule.
