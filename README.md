# FairTask

Python prototype for allocating autonomous-vehicle intervention requests to
qualified human operators. The final comparison will cover SIM-F(PS), GTW and
GWU. This branch implements **only PS** and shared contracts for the three members.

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
```

On Linux/macOS use `.venv/bin/python` instead. The example prints JSON to stdout;
it does not run a simulation or save experiment results. Expected optimum:
`x(w1,A)=0.25`, `x(w2,A)=0.75`, `x(w1,B)=1`, `x(w2,B)=0`,
both workloads `0.5`, and `z=0.5` (the example spells IDs `operator_1/2`).

Public entry points: `from fairtask import PSProblem, solve_ps, SolveStatus`.
Validated with Python 3.12.10, NumPy 2.2.6, SciPy 1.17.1 and pytest 9.2.0;
see the handoff for the local verification-environment details.
See [interfaces](docs/INTERFACES.md), [model](docs/SPEC.md),
[ownership](docs/TEAM_OWNERSHIP.md) and [member A handoff](docs/handoffs/member_a.md).

The original `rho <= 1` constraint is retained. An optimal result at `rho=1`
is mathematically feasible but does not establish finite steady-state waiting.
Never consume probabilities unless `status == SolveStatus.OPTIMAL`.

## Collaboration

Use `feature/member-a-ps`, `feature/member-b-simulator`, and
`feature/member-c-experiments`; review PRs before merging to the shared base.
Do not force-push shared branches. Agree interface changes across members.
The remote was empty at checkout, so this feature has a root commit and no
existing base history. A normal PR needs an agreed, existing base branch;
no `main` commit or merge is performed by this task.

Not implemented: SIM-F(PS), simulator, GTW/GWU, data loaders, metrics or experiments.
