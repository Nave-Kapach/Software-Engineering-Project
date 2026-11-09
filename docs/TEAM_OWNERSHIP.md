# Team ownership

| Member | Leads | Boundary |
| --- | --- | --- |
| A (Nave) | PS LP, allocation probabilities, later SIM-F, component tests | Does not implement simulator or experiment metrics |
| B | Event simulator, operators, queues, GTW, GWU | Consumes static contracts and PSResult, not LP internals |
| C | Data loading, FAIR-T/FAIR-S, experiments, plots, analysis | Produces PSProblem and consumes future event logs |

Shared: README, SPEC and INTERFACES. Review contract changes together before
merging. Each member reviews a test from another component, runs the manual
example and explains the entire input -> LP -> policy -> simulation -> metrics
pipeline. All members contribute to the report and presentation and document AI
use and actual validation. Names for members B/C remain to be supplied.

Use separate feature branches and PR review; never edit main directly. Since the
remote is initially empty, the team must agree its first base-history setup
before ordinary feature PRs can be opened. Do not independently create unrelated
root histories for B and C: start their branches from an agreed common commit.
