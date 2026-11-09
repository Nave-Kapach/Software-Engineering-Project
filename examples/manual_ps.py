"""Small deterministic PS demonstration; rates are per hour."""

import json

from fairtask import PSProblem, SolveStatus, solve_ps


def main() -> None:
    problem = PSProblem(
        workers=("operator_1", "operator_2"), task_types=("A", "B"),
        arrival_rates={"A": 4, "B": 2},
        service_rates={("operator_1", "A"): 6, ("operator_1", "B"): 6,
                       ("operator_2", "A"): 6},
        qualifications=frozenset({("operator_1", "A"), ("operator_1", "B"),
                                 ("operator_2", "A")}), time_unit="hour",
    )
    result = solve_ps(problem)
    print(json.dumps({"status": result.status.value, "z": result.z,
                      "probabilities": {i: {j: result.probabilities[i, j]
                                            for j in problem.task_types}
                                        for i in problem.workers},
                      "workloads": dict(result.workloads),
                      "strictly_stable": result.strictly_stable}, indent=2))
    if result.status is not SolveStatus.OPTIMAL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
