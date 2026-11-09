"""PS followed by two SIM-F decisions, using mocked availability only."""

import json

import numpy as np

from fairtask import PSProblem, SimFPSPolicy, SolveStatus, solve_ps
from fairtask.interfaces import AllocationContext, AllocationRequest, OperatorSnapshot


def main() -> None:
    problem = PSProblem(
        ("operator_1", "operator_2"), ("A", "B"), {"A": 4, "B": 2},
        {("operator_1", "A"): 6, ("operator_1", "B"): 6, ("operator_2", "A"): 6},
        frozenset({("operator_1", "A"), ("operator_1", "B"), ("operator_2", "A")}),
        time_unit="hour",
    )
    result = solve_ps(problem)
    if result.status is not SolveStatus.OPTIMAL:
        raise SystemExit(result.message)
    policy = SimFPSPolicy(problem, result, np.random.default_rng(42))
    state = AllocationContext(now=1, operators=(
        OperatorSnapshot("operator_1", False, .5, current_task_type="A", elapsed_service=.1),
        OperatorSnapshot("operator_2", True, .5),
    ))
    # Independent decisions on the same mocked state, not a simulation:
    # A goes to free operator_2; B must go to busy qualified operator_1.
    print(json.dumps({"ps_status": result.status.value, "ps_z": result.z,
                      "A": policy.choose_worker(AllocationRequest("a", "A", 1), state),
                      "B": policy.choose_worker(AllocationRequest("b", "B", 1), state)}, indent=2))


if __name__ == "__main__":
    main()
