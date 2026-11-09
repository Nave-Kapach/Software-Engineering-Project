# Member A handoff

## Final handoff review

Verdict: ready for member B component integration; no blocking algorithm or
packaging defect found for the documented inputs. Full simulator integration
and empirical fairness are still outside this delivery. No runtime code or
tests changed during this final review.

Reviewed implementation commit: `8f2564d8e536f4edcb58829bdef9f8c6b2647916`.
Compared PS with equations (10)-(13) and SIM-F with Algorithm 2 in
[arXiv v1](https://arxiv.org/html/2407.00032v1). Verified rate/mean distinction,
per-type probability sums, qualified-edge variables, rho<=1, minimizing z,
positive-mass free-worker normalization, approved zero-mass fallback, injected
RNG and absence of queue mutation/future service information. PS at rho=1 is
mathematically feasible, not a finite-wait guarantee. SIM-F inherits no static
PS optimality guarantee for its measured queueing performance.

Clean verification used a Git archive of that commit, a fresh venv with
include-system-site-packages=false, a built non-editable FairTask wheel and
freshly installed declared dependencies. No preexisting editable install or
working-tree source was required. Commands, run from the exported source:

```text
<clean-python> -m pip install "<exported-source>[dev]"
<clean-python> -I -m pytest -q
<clean-python> -I examples/manual_ps.py
<clean-python> -I examples/manual_simf.py
```

Results: **76 passed in 5.11s**. Python 3.12.10, NumPy 2.5.4, SciPy 1.18.1,
pytest 9.2.0. The PS example returned z=0.5 and 25%/75% for A, 100%/0% for B.
The mocked-state integration returned A=operator_2 and B=operator_1. Both examples
imported the installed wheel; the tests used the clean exported source via the
project's pytest configuration. This supersedes the historical clean-environment
limitation recorded under task 1 below.

PR [#1](https://github.com/Nave-Kapach/Software-Engineering-Project/pull/1) was
verified via authenticated read-only API access: open, not merged, base main at
437b3ee491650032920408dea6c55e9ef31bc59c, head feature/member-a-simf. Its eight
files are policy code/export, policy tests/example and member A documentation.
No simulator, GTW/GWU, data pipeline or metrics changes. PS code and tests are
already in main and are unchanged by this PR. Earlier notes saying PR creation
failed describe the prior delivery attempt, not the current PR state.

Nonblocking robustness limitation: type annotations are not runtime coercion.
Probed workers=None and context.operators=None produce TypeError rather than
ValueError. These violate the documented sequence/snapshot types. Member B must
construct records as below; INTERFACES now states the limitation explicitly.
No feature expansion or runtime change was made to address out-of-contract types.

### Copyable example for member B

```python
import numpy as np
from fairtask import PSProblem, SimFPSPolicy, SolveStatus, solve_ps
from fairtask.interfaces import AllocationRequest, AllocationContext, OperatorSnapshot

problem = PSProblem(
    workers=("w1", "w2"), task_types=("A", "B"),
    arrival_rates={"A": 4, "B": 2},
    service_rates={("w1", "A"): 6, ("w1", "B"): 6, ("w2", "A"): 6},
    qualifications=frozenset({("w1", "A"), ("w1", "B"), ("w2", "A")}),
    time_unit="hour",
)
result = solve_ps(problem)
if result.status != SolveStatus.OPTIMAL:
    raise RuntimeError(result.message)
policy = SimFPSPolicy(problem, result, np.random.default_rng(42))
context = AllocationContext(now=1.0, operators=(
    OperatorSnapshot("w1", False, 0.5, current_task_type="A", elapsed_service=0.1),
    OperatorSnapshot("w2", True, 0.5),
))
worker_a = policy.choose_worker(AllocationRequest("request-a", "A", 1.0), context)
worker_b = policy.choose_worker(AllocationRequest("request-b", "B", 1.0), context)
assert (worker_a, worker_b) == ("w2", "w1")
print(worker_a, worker_b)
```

These are two independent calls on one mocked state. In a real simulator, B must
apply each returned ID, update queues/availability, and build a new context before
the next arrival. Bind one policy/RNG per run, not per request. Supply one snapshot
for every worker, native bool availability, consistent time units and current
information only. A returned busy worker means enqueue, not reject. Queue and
service management remain exclusively with B. Run the same PSProblem/result pair;
do not reuse a result after changing rates or qualifications without solving again.

## Task 2 delivery: SIM-F(PS)

Current branch: `feature/member-a-simf`. Approved base:
`437b3ee491650032920408dea6c55e9ef31bc59c`.
Created and pushed main at exactly that commit with explicit user approval;
created this feature from main with a clean working tree. Neither the PS branch
nor the default branch was changed. Main receives no feature commits or merge.

Implemented `fairtask.SimFPSPolicy(problem, result, rng,
validation_tolerance=1e-7)` with `choose_worker(request, context) -> str`, matching
the existing AllocationPolicy protocol. It validates/copies PS probability
columns, prefers free qualified positive-probability workers, and normalizes
their probabilities. If none exist, it samples the original PS column. This is
the team's approved zero-mass completion, not a claim that the paper specifies
the missing case. Tiny positive probabilities are retained. RNG is injected.
PS model and solver files are unchanged. No queues, simulator, GTW/GWU, metrics,
data pipeline or large experiments were implemented.

Files added: src/fairtask/policies.py, tests/test_simf.py,
examples/manual_simf.py. Files updated: src/fairtask/__init__.py, README.md,
docs/INTERFACES.md, docs/SPEC.md, docs/handoffs/member_a.md.

Member B can bind the PS result and a per-run NumPy Generator once, then call
choose_worker with AllocationRequest and AllocationContext at each arrival.
Context must contain one OperatorSnapshot per worker with authoritative is_free
flags. The returned string is applied to the simulator's queue by B. A busy
selection is valid in fallback; never interpret it as rejection. See INTERFACES
for units, error handling and the full example.

Validation executed in the previously recorded local environment:

- Before development: `python -m pytest -q`: 40 passed; manual_ps.py still gave
  x(1,A)=0.25, x(2,A)=0.75, x(1,B)=1, x(2,B)=0, z=0.5.
- After development: `.venv/Scripts/python.exe -m pytest -q`: **76 passed**
  (40 existing + 36 new cases). New checks include weighted selection (4,000
  fixed-seed unit-test draws per distribution), zero-mass fallback, unqualified
  workers, malformed probabilities/snapshots, seed replay, immutable inputs,
  tiny positive mass and full PS -> SIM-F integration.
- `.venv/Scripts/python.exe examples/manual_simf.py`: ps_status=optimal,
  ps_z=0.5, A=operator_2 (free), B=operator_1 (qualified but busy).
- `git diff --check`: passed. No experiment performance results are claimed.

Initial collection found a pytest-reserved parameter name; it was corrected
before the successful full run. No test success is inferred from inspection.

Ready for component integration with B using mocked state tests; full simulator
integration and empirical fairness evaluation remain untested and belong to B/C.
Reproducibility requires recorded NumPy version, worker ordering and RNG state.
The policy validates supplied routing probabilities, not an independent proof
of optimality for a manually forged PSResult.

AI use: Codex assisted implementation, source verification, tests and docs.
Verified against Algorithm 2 and actual executed tests; no researcher code copied.
Implementation commit: `9ab8829909a94d771dbb82a6c3d136fc291b9550`, pushed to
`origin/feature/member-a-simf`. The following documentation commit records this
hash; `git rev-parse HEAD` gives the final handoff tip.

PR creation through the GitHub connector was attempted but the tool returned
unavailable. No PR was created and no merge occurred. A review/PR can be opened
with main explicitly selected as the base:
https://github.com/Nave-Kapach/Software-Engineering-Project/compare/main...feature/member-a-simf

## Task 1 historical record

## Work delivered

Independent PS implementation using SciPy linprog/HiGHS, exact equations (10)-(13),
immutable shared model, explicit solver statuses, independent output validation,
and static allocation contracts. No researcher code copied. No 0.99 cap added.
No SIM-F, simulator, GTW/GWU, metrics, data loading or large experiments.

The remote was empty. No existing code was overwritten. The work branch is
`feature/member-a-ps`, with no existing shared base commit. Main was not changed.

## Files

- .gitignore, pyproject.toml, README.md
- src/fairtask/__init__.py, model.py, optimization.py, interfaces.py
- examples/manual_ps.py; tests/test_ps.py
- docs/TEAM_OWNERSHIP.md, INTERFACES.md, SPEC.md, handoffs/member_a.md

## Public API and integration

PSProblem, solve_ps, PSResult, SolveStatus are exported by fairtask.
AllocationRequest, OperatorSnapshot, AllocationContext and AllocationPolicy are
in fairtask.interfaces. See INTERFACES.md for fields, units and failure semantics.
Member B consumes result.probabilities only after status OPTIMAL; matrix-building
internals need not be imported. Member C constructs PSProblem and later measures
actual fairness; static workload predictions do not replace empirical metrics.

## Validation

Executed `.venv/Scripts/python.exe -m pytest -q`: **40 passed**. Coverage includes
the 25%/75%/100% manual example, identical workers, heterogeneous service rates,
independent workload/probability checks, unit conversion, no-edge and local/total
overload infeasibility, malformed input, solver errors and invalid solver output.
Loads 0.995 and 1 are accepted (no 0.99 cap); at 1 strictly_stable is false.

Executed local editable installation with `pip install --no-build-isolation
--no-deps -e .`, then `.venv/Scripts/python.exe examples/manual_ps.py`:
status optimal, z=0.5, x(1,A)=0.25, x(2,A)=0.75, x(1,B)=1, x(2,B)=0,
both workloads 0.5. No large experiment was run.

Environment: Python 3.12.10, NumPy 2.2.6, SciPy 1.17.1, pytest 9.2.0.
The sandbox initially prevented ensurepip; the local environment was configured
with --without-pip --system-site-packages to reuse installed NumPy/SciPy, with
pytest/setuptools installed locally. This is a verification-environment workaround;
the normal clean installation instructions are in README. A standalone clean
environment with freshly downloaded NumPy/SciPy has not been tested here.

## Remaining decisions

Agree shared base-history initialization before PR/branches for B and C. Confirm
runtime snapshot assumptions and Algorithm 2 zero-mass behavior in the next task.
No simulation stability guarantee is asserted for the future SIM-F implementation.

## AI use

Codex assisted source reading, design, implementation, tests and documentation.
Validation is by the executed tests/example recorded above; team members must
review the derivation and understand the code. No experimental results fabricated.

## Commit identity

Implementation commit: `ccc8efbb4ba690cb75bf177a8e0d1d5d367f5797`.
Branch: `feature/member-a-ps`, pushed to `origin/feature/member-a-ps`.
This following documentation commit records the implementation hash without a
self-referential hash requirement. Use `git rev-parse HEAD` for the latest tip.

GitHub remote:
https://github.com/Nave-Kapach/Software-Engineering-Project/tree/feature/member-a-ps

After pushing the first branch, remote HEAD points to feature/member-a-ps.
`git ls-remote --symref origin HEAD refs/heads/main refs/heads/feature/member-a-ps`
confirmed that main does not exist. A PR was not opened: there is no distinct
existing base branch/history. No main branch was created or modified and no
merge was performed. The team must approve a shared-base setup before a normal
PR can be made; do not fabricate unrelated histories for other members.
