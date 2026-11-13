# FairTask

Python prototype for allocating autonomous-vehicle intervention requests to
qualified human operators. The integration workspace combines **PS and SIM-F(PS)**,
GTW, GWU, the event simulator, validation and the shared experiment pipeline.

Paper 5: Trabelsi, Xu and Kraus, *Design a Win-Win Strategy That Is Fair to Both
Service Providers and Tasks When Rejection Is Not an Option* (2024).
[Paper](https://arxiv.org/pdf/2407.00032) ·
[research repository](https://github.com/yohayt/two_sided_fairness).
The implementation is independent; no researcher code was copied.

## Install and run

Python 3.11+; use one consistent unit for all arrival/service rates.
From the repository root (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe examples/manual_ps.py
.\.venv\Scripts\python.exe examples/manual_simf.py
```

On Linux/macOS use `.venv/bin/python` instead. The example prints JSON to stdout;
it does not run a simulation or save experiment results. Expected optimum:
`x(w1,A)=0.25`, `x(w2,A)=0.75`, `x(w1,B)=1`, `x(w2,B)=0`,
both workloads `0.5`, and `z=0.5` (the example spells IDs `operator_1/2`).

Public entry points: `from fairtask import PSProblem, solve_ps, SolveStatus, SimFPSPolicy`.
The SIM-F example reuses mocked availability for two independent decisions:
A selects free operator_2; B selects busy qualified operator_1. No queues are
created. See INTERFACES for constructing snapshots in member B's simulator.
Validated with Python 3.12.10, NumPy 2.2.6, SciPy 1.17.1 and pytest 9.2.0;
see the handoff for the local verification-environment details.
See [interfaces](docs/INTERFACES.md), [model](docs/SPEC.md),
[ownership](docs/TEAM_OWNERSHIP.md) and [member A handoff](docs/handoffs/member_a.md).

The original `rho <= 1` constraint is retained. An optimal result at `rho=1`
is mathematically feasible but does not establish finite steady-state waiting.
Never consume probabilities unless `status == SolveStatus.OPTIMAL`.

## Collaboration

Use `feature/member-a-ps`, `feature/member-a-simf`, `feature/member-b-simulator`, and
`feature/member-c-experiments`; review PRs before merging to the shared base.
Do not force-push shared branches. Agree interface changes across members.
The remote was initially empty. With explicit team approval, main was created
at `437b3ee491650032920408dea6c55e9ef31bc59c`, preserving the PS history. The SIM-F
branch starts from that base. The default branch remains feature/member-a-ps;
this task does not change it, alter the PS branch, or merge to main. New team
branches should start from the agreed main history, not unrelated root commits.

## Integration measurement update

The current integration branch includes the simulator, policies and experiment
pipeline. FAIR-S now measures service overlap with an explicit `[0, H]` window,
using `H = loaded.horizon_hours` for all policies and seeds in each configuration.
The simulator still drains all tasks, and FAIR-T uses the full completed logs.
`compute_metrics` and `run_single_trial` require `measurement_horizon` explicitly.
See [the measurement contract](docs/SPEC.md#fair-s-measurement-window) for edge
cases and export metadata.

Existing CSVs and plots in `results/` are historical outputs from before the
integration fixes. They have not been regenerated and do not represent the new
FAIR-S measurement window. Future exports include the measurement start, end,
duration, time unit and FAIR-S definition separately from full completion time.

## Dataset provenance and workload construction

The bundled `data/nyc_311_sample.csv` contains **2,000 data rows**, excluding its
header, with `unique_key`, `created_date`, `closed_date` and `complaint_type`.
It is identified in the project as an NYC 311 sample. Its schema corresponds to
the official [NYC Open Data 311 Service Requests dataset](https://data.cityofnewyork.us/d/erm2-nwe9).
**The exact extraction query, acquisition date and acquisition history of this
particular sample are unverified.** The matching schema does not authenticate
the sample's provenance. Reproduction uses the bundled file, not a fresh query
against the changing public dataset. Its current SHA-256 is
`03610c9ef01507d78a72a610f2ebc4880d098403feb936317d2c11bd684c7d28`.

The loader performs these operations in order:

1. Read UTF-8 CSV (optional BOM); normalize header case and surrounding spaces.
   Strip timestamp/type/ID fields. Skip rows with missing timestamps/types or
   timestamps rejected by `datetime.fromisoformat`; strip a trailing `Z` before
   parsing. There is no timezone conversion. Missing/empty IDs fall back to a
   row-index ID; whitespace-only IDs and duplicates are rejected by the simulator.
2. Sort valid rows chronologically, preserving file order for equal timestamps.
   Rank types by descending frequency over all parsed rows, breaking ties by
   type name, and retain the top four for the default experiments.
3. Keep the earliest **400** retained requests (`ExperimentConfig.max_requests`).
   The standalone loader's default cap is 500; the experiment grid supplies 400.
   Remove types absent after truncation. Fewer than two retained requests fail.
4. Subtract the first selected timestamp and convert offsets to hours. Set
   `H=max(last arrival offset, 0.001)` hours and estimate each arrival rate as
   its selected count divided by H. The current grid uses 400 requests, four
   active types and H approximately 2.00528 hours.

Request IDs, creation times and complaint categories come from the local trace;
offsets and arrival rates are derived from it. The six operators, their cyclic
qualification graph, speed factors and calibrated service rates are modeled.
Service durations are sampled exponentially. `closed_date` is unused and is
not interpreted as a service duration. NYC 311 provides an external, timestamped
arrival-workload proxy; these records are municipal complaints, not measured
autonomous-vehicle interventions or evidence of actual operator performance.

## Experiment interpretation and replay

The grid contains three one-variable-at-a-time comparisons with three levels:

| Variable | Requested levels | Effective interpretation |
| --- | --- | --- |
| Global load | 0.55, 0.75, 0.90 | Arrival-rate sum / worker-capacity sum; service rates are recalibrated while arrivals stay fixed |
| Skill overlap | 0.35, 0.65, 1.00 | With four active types: 1, 3, 4 skills per worker, giving 25%, 75%, 100% graph density |
| Speed heterogeneity | 1.00, 1.75, 2.50 | Fastest/slowest worker rate, with global load held at 0.75 |

The baseline `(load=0.75, overlap=0.65, speed=1.75)` appears in all three groups:
there are **nine comparison positions and seven unique configurations**. Repeated
baseline positions with the same seeds reuse the same stochastic replications;
do not pool them as extra independent trials. The loader rounds skills using
`max(1, round(overlap * active_type_count))` and guarantees type coverage.
For the current sample, input/LP inspection gives z approximately **0.99951923**
at the lowest overlap, despite global load 0.75. Qualification bottlenecks can
nearly saturate an operator. This is a static LP result, not a simulation result
or a steady-state waiting-time guarantee.

The default seeds are **100 through 109**, giving ten stochastic replications
per policy/configuration, conditional on the same fixed arrival trace and model.
Policies are compared in pairs using the same configuration, arrivals and seed.
The process-global Python service RNG is reseeded for every trial; service draws
are consumed in service-start order and are not keyed to request IDs. SIM-F(PS)
also uses a fresh NumPy Generator for routing. GTW/GWU choose operators
deterministically but have stochastic outcomes because service durations vary.
Run sequentially, without other code consuming the global service RNG mid-trial.
Each trial creates a fresh simulator and policy. Summaries report means and
sample standard deviations; distinct seeds alone are not proof of independence.

Within `run_all_experiments`, measured runtime includes policy construction and
simulation. It excludes dataset loading, the shared offline PS solve, metric
computation, validation after simulation, metadata collection and output writing.
FAIR-S uses the shared [0,H] window; FAIR-T covers the fully drained run.
Invalid trials or non-finite exported metrics abort the experiment before export.

The metadata JSON retains existing fields and adds environment versions, dataset
and source fingerprints, Git HEAD/dirty status, effective model parameters and
the full available PS probability matrix. See [metadata details](docs/INTERFACES.md#experiment-reproducibility-metadata).
Keep the actual dirty source files as well: fingerprints identify bytes but do
not archive them, and HEAD alone cannot reproduce an uncommitted implementation.
Start a fresh Python process and keep code/data unchanged throughout the run.
Cross-version/platform bitwise replay and an identical choice among nonunique LP
optima are not guaranteed; the recorded PS matrix identifies the solution used.

After explicit approval, run from the repository root using a fresh directory.
The example below refuses an existing directory; the function's historical
default output directory remains `results`.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from fairtask.experiments import run_all_experiments; out=Path('results/final_integration_2026-11-13'); out.mkdir(parents=True, exist_ok=False); run_all_experiments(output_dir=out)"
```

This preparation step has not run the final matrix or regenerated any plots.
