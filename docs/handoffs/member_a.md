# Member A handoff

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

The implementation commit is the commit that introduces this handoff. Obtain its
exact ID with `git log --diff-filter=A --format=%H -- docs/handoffs/member_a.md`.
A literal ID will be recorded in a following documentation commit, avoiding a
self-referential hash. Branch: feature/member-a-ps. No merge to main.
