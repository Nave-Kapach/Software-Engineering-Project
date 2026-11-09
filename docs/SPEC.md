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
waiting, not max individual wait. The metrics belong to member C and are absent.
