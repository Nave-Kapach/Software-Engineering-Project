# FairTask

## Final Submission

- [Final report (PDF)](deliverables/FairTask_Final_Report_Draft.pdf)
- [Presentation (PowerPoint)](deliverables/FairTask_Presentation_Draft.pptx)
- [Presenter notes (Hebrew)](docs/presentation/FairTask_Presenter_Notes_HE.md)
- [Live demo](examples/demo_end_to_end.py)
- [Final experiment results and plots](results/final_integration_2026-11-13)

After [installation](#install-and-run), run the demo from the repository root.

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe examples/demo_end_to_end.py
```

Linux:

```bash
.venv/bin/python examples/demo_end_to_end.py
```

**Use a new output directory for every experiment replay** to avoid overwriting
existing results. Follow the [safe replay commands](#reproduce-safely-into-a-new-directory).

Run the full test suite from a Git clone so the experiment metadata test can
read the commit ID. In an extracted ZIP without `.git`, that test may fail
because Git cannot resolve `HEAD`.

## Overview

Python research prototype for allocating autonomous-vehicle intervention requests
to qualified human operators without rejecting requests, while evaluating fairness
to both operators and task types. The integrated system contains:

- **PS**: a static linear program minimizing the maximum predicted operator
  workload, returning allocation probabilities and feasibility diagnostics.
- **SIM-F(PS)**: routing using PS probabilities, preferring free qualified
  operators with positive probability; if none are available, sampling the
  original distribution and queueing at the chosen operator.
- **GTW**: greedy estimated waiting time, using queued expected durations and
  `max(0, expected active duration - elapsed service)`; this clamp is an
  engineering clarification. **GWU**: greedy observed operator utilization,
  including elapsed active service. Both break ties by worker ID.
- An event simulator with FIFO queues and exponential service durations;
  completed-task logs, validation, FAIR-S/FAIR-T metrics, and a shared experiment
  and plotting pipeline.

Paper 5: Trabelsi, Xu and Kraus, *Design a Win-Win Strategy That Is Fair to Both
Service Providers and Tasks When Rejection Is Not an Option* (2024).
[Paper](https://arxiv.org/pdf/2407.00032) ·
[research repository](https://github.com/yohayt/two_sided_fairness).
The project implements its own Python model and simulation pipeline.

## Install and run

Requirements: Python **3.11+**, its `venv` and `pip` modules, and Git to obtain the
repository. NumPy and SciPy are runtime dependencies; `dev` installs pytest and
`plots` installs Matplotlib. The constraints in [pyproject.toml](pyproject.toml)
are ranges, not a locked environment. Installation needs package access (or a
prepared local package cache). Use the repository root as the working directory
for every command below; all rates and timestamps must use one consistent unit.

Windows PowerShell (no environment activation required):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,plots]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe examples/manual_ps.py
.\.venv\Scripts\python.exe examples/manual_simf.py
```

Linux (install Python 3.11+ and the distribution's venv/pip support first):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,plots]"
.venv/bin/python -m pytest -q
.venv/bin/python examples/manual_ps.py
.venv/bin/python examples/manual_simf.py
```

If an existing `.venv` belongs to another machine or interpreter, create a fresh
environment at a new path and substitute that path in the commands.
Both examples print JSON to stdout; they do not run the event simulator or save
experiment results. Expected optimum for `manual_ps.py`:
`x(w1,A)=0.25`, `x(w2,A)=0.75`, `x(w1,B)=1`, `x(w2,B)=0`,
both workloads `0.5`, and `z=0.5` (the example spells IDs `operator_1/2`).

Public entry points: `from fairtask import PSProblem, solve_ps, SolveStatus, SimFPSPolicy`.
The SIM-F example reuses mocked availability for two independent decisions:
A selects free operator_2; B selects busy qualified operator_1. No queues are
created. For a runnable event simulation and metric calculation see
[the API guide](docs/api.txt). The committed final experiment metadata records
Python 3.12.10, NumPy 2.2.6 and SciPy 1.17.1; it does not pin future installations.
See [interfaces](docs/INTERFACES.md), [model](docs/SPEC.md),
[ownership](docs/TEAM_OWNERSHIP.md) and [member A handoff](docs/handoffs/member_a.md).

The original `rho <= 1` constraint is retained. An optimal result at `rho=1`
is mathematically feasible but does not establish finite steady-state waiting.
Never consume probabilities unless `status == SolveStatus.OPTIMAL`.

## Metrics and measurement window

FAIR-S measures maximum operator utilization within an explicit `[0, H]` window,
using `H = loaded.horizon_hours` for all policies and seeds in each configuration.
The simulator still drains all tasks, and FAIR-T uses the full completed logs.
`compute_metrics` and `run_single_trial` require `measurement_horizon` explicitly.
See [the measurement contract](docs/SPEC.md#fair-s-measurement-window) for edge
cases and export metadata.

For each operator, sum `max(0, min(service_end, H) - max(service_start, 0))`
over that operator's logs and divide by H. FAIR-S is the maximum of these
utilizations. Include idle operators in the utilization spread and Jain index.
Do not divide the fully drained busy time by H. A value above `1 + 1e-9` is
invalid, not clipped. H must be finite and positive for a nonempty run; H=0 is
accepted only without arrivals or completions (FAIR-S/spread=0, Jain=1).

FAIR-T is `max_type mean((service_start - arrival) * assigned_service_rate)`:
normalize each completed task's wait by its assigned worker/type rate **before**
averaging within its type. FAIR-T is dimensionless; `fair_t_raw` is the maximum
per-type mean raw wait. Overall mean and nearest-rank p95 waits remain in the
model's time unit. Types with no completed tasks receive mean zero.
FAIR-S/FAIR-T are maximum-load/maximum-wait objectives (lower is better), not Jain
indices. The Jain index is a separate metric (higher is more balanced).

`total_time` records full completion including queue drain; separate fields
record measurement start, end, duration, time unit and FAIR-S definition.

## Final results and plots

The final integrated results include:

- [raw_trials.csv](results/final_integration_2026-11-13/raw_trials.csv): 270 trials
  (nine positions x three policies x ten seeds).
- [summary_metrics.csv](results/final_integration_2026-11-13/summary_metrics.csv):
  27 policy/configuration summaries, with means and sample standard deviations.
- [experiment_metadata.json](results/final_integration_2026-11-13/experiment_metadata.json):
  seeds, measurement window, environment, fingerprints, model and PS solutions.
- [System load](results/final_integration_2026-11-13/plots/1_system_load.png),
  [skill overlap](results/final_integration_2026-11-13/plots/2_skill_overlap.png),
  [speed heterogeneity](results/final_integration_2026-11-13/plots/3_speed_heterogeneity.png):
  corrected comparison figures from PR #5. Error bars show sample standard
  deviations, not confidence intervals. Panels show FAIR-S, normalized FAIR-T,
  mean wait in hours and policy-construction-plus-simulation runtime in ms.

The CSVs and plots directly under `results/` and `results/plots/` are older
outputs, lacking the final shared-window metadata. They are retained for history;
use the final subdirectory for reporting. The final metadata records a dirty
working tree at execution time; its HEAD alone does not identify all executed
source bytes. Source fingerprints and the committed implementation provide
additional provenance, not a guarantee of bitwise replay.
The runtime package source fingerprints match the current implementation.
`pyproject.toml` was subsequently updated in PR #5 to add the `plots` extra, so
its current fingerprint differs from the one recorded with the final trials;
this packaging change did not rerun those trials.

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

### Reproduce safely into a new directory

Run from the repository root in a fresh Python process. These examples run the
full 270-trial matrix with seeds 100 through 109 on the bundled data, exporting
`raw_trials.csv`, `summary_metrics.csv` and `experiment_metadata.json`.
The `exist_ok=False` guard refuses an existing directory before any experiment
starts.

PowerShell:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from fairtask.experiments import run_all_experiments; out=Path('results/replay_new'); out.mkdir(parents=True, exist_ok=False); run_all_experiments(csv_path='data/nyc_311_sample.csv', output_dir=out)"
```

Linux:

```bash
.venv/bin/python -c "from pathlib import Path; from fairtask.experiments import run_all_experiments; out=Path('results/replay_new'); out.mkdir(parents=True, exist_ok=False); run_all_experiments(csv_path='data/nyc_311_sample.csv', output_dir=out)"
```

The function itself permits existing output directories and writes CSV/JSON in
write mode. Always keep the guard and explicit `output_dir`; its historical
default is `results`. Running the experiments module directly also uses that
default and can overwrite the older outputs.

For a shorter export smoke check, replace the call above with
`run_all_experiments(csv_path='data/nyc_311_sample.csv', output_dir=out, seeds=(100,))`
and use another unused directory name. This runs 27 trials across the same nine
positions and three policies. One-seed standard deviations are zero by convention;
this check does not replace the ten-seed results. A single-configuration API run
is shown in [docs/api.txt](docs/api.txt).

### Generate plots without changing final artifacts

[scripts/plot_results.py](scripts/plot_results.py) reads summaries; it does not
run simulations. Inspect its CLI or generate figures into a new directory:

```powershell
.\.venv\Scripts\python.exe scripts/plot_results.py --help
.\.venv\Scripts\python.exe scripts/plot_results.py --input results/final_integration_2026-11-13/summary_metrics.csv --output-dir results/plots_review_new
```

```bash
.venv/bin/python scripts/plot_results.py --help
.venv/bin/python scripts/plot_results.py --input results/final_integration_2026-11-13/summary_metrics.csv --output-dir results/plots_review_new
```

For a replay, substitute `results/replay_new/summary_metrics.csv` as input and
`results/replay_new/plots` as output. The aliases `--summary-csv` and `--plots-dir`
are equivalent to `--input` and `--output-dir`. Each run produces
`1_system_load.png`, `2_skill_overlap.png`, `3_speed_heterogeneity.png`.
All three destinations are checked before writing; an existing target PNG raises
`FileExistsError`. With no arguments, the CLI reads the final summary and targets
the committed final `plots` directory, so it refuses to overwrite those PNGs.
Older CSVs without complete measurement-window fields are accepted, but figures
do not claim a shared [0,H] window for them.

## Team and responsibility

The [ownership record](docs/TEAM_OWNERSHIP.md) and commit history support these
assignments. Only verified names/author identifiers are listed:

| Member | Verified identification | Responsibility supported by project records |
| --- | --- | --- |
| A | Nave (Git author `Nave-Kapach`) | PS LP, allocation probabilities, SIM-F(PS), component tests; integration validation and final plot fixes |
| B | Yakir (Git author `yakir`) | Event simulator, operator state and queues, GTW, GWU, simulator/API handoff |
| C | Git author `elonj` (personal name unconfirmed) | NYC 311 loading, FAIR-S/FAIR-T, experiment matrix, plots and SIM-F integration into experiments |

The ownership document does not supply personal names for B/C; B's first name is
supported by the simulator/handoff commit author. C's identifier is retained
without inferring a personal name or surname. Shared report/presentation duties
in the ownership plan describe intended responsibilities, not verified completed
contributions. Some handoff documents preserve earlier development context;
the runnable [API guide](docs/api.txt), current code and final results above
describe the integrated system.
