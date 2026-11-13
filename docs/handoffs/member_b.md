# Handoff: Member B (Simulator & Policies)

## Overview
I have completed the implementation of the discrete event simulator and the dynamic allocation policies (GTW and GWU), as defined in `TEAM_OWNERSHIP.md` and the paper's requirements.

## Files Added
* `simulator/simulator.py`: Contains the `EventSimulator` engine, event classes (`ArrivalEvent`, `CompletionEvent`), and the output definitions (`TaskLog`).
* `policies/gtw_policy.py`: Implements the Greedy Time Waiting (`GTWPolicy`) algorithm.
* `policies/gwu_policy.py`: Implements the Greedy Worker Utilization (`GWUPolicy`) algorithm.

## How it Works (For Member C)
The simulator does not generate its own arrivals; it is purely an event-processing engine. This allows Member C full control over the distribution of incoming tasks for experiments.

### Integration Example
To run an experiment and gather metrics for FAIR-T/FAIR-S, initialize the simulator with Member A's `PSProblem`, a chosen policy, and a list of arrivals:

```python
import random
from fairtask.model import PSProblem
from simulator.simulator import EventSimulator
from policies.gtw_policy import GTWPolicy

# 1. Provide the static problem (Member A's format)
problem = PSProblem(...) 

# 2. Initialize Policy and Simulator
rng = random.Random(42)
policy = GTWPolicy(problem, rng)
sim = EventSimulator(problem, policy)

# 3. Define arrivals: List of (arrival_time, task_id, task_type)
arrivals = [
    (0.0, "req_1", "type_A"),
    (0.5, "req_2", "type_B"),
]

# 4. Run Simulation
sim.run(arrivals)

# 5. Extract Logs for Metrics
logs = sim.completed_tasks_log 
# logs is a list of TaskLog(task_id, task_type, worker_id, arrival_time, start_service_time, end_service_time)
```

### Notes on Metrics (FAIR-T & FAIR-S)
* **FAIR-T (Relative Wait Times):** For each completed task compute `(log.start_service_time - log.arrival_time) * problem.service_rates[(log.worker_id, log.task_type)]`. Average these normalized waits by task type, then take the maximum type mean. Do not average service rates first. Raw waiting statistics remain separate and unchanged.
* **FAIR-S (Utilization):** Pass `measurement_horizon=loaded.horizon_hours` explicitly
  to `compute_metrics` or `run_single_trial`, shared by all policies and seeds in a
  configuration. After full drain, sum each worker's completed service overlaps
  `max(0, min(end, H) - max(start, 0))` with `[0, H]`, divide by H and take the
  maximum. Spread and Jain use these same utilizations. Full `busy_time_total`
  and `sim.clock` do not define the measurement window. `total_time` remains the
  full completion clock; separate `measurement_start`, `measurement_end`,
  `measurement_duration` and `fair_s_definition` fields record the measurement
  and are exported with the time unit. H must be finite and positive, except
  zero is accepted for no arrivals and no logs (zero utilizations/FAIR-S/spread,
  Jain=1). Negative/non-finite H is always rejected. See SPEC for the tolerance
  and export contract. Existing results and plots have not been regenerated.
* **GWU decisions:** `OperatorSnapshot.busy_time` contains completed service time. For a busy worker with a current task, GWU adds `elapsed_service` to account for work already done on that task. It uses no future durations and does not alter simulator scheduling.

## Next Steps
1. **Coordinate Base Commit:** I need to branch off a synchronized commit. Let's agree on the base history before I open PR #2 for these files.
2. **SIM-F Integration:** Once Member A completes the SIM-F algorithm, it can simply inherit `AllocationPolicy` and be passed into `EventSimulator` seamlessly.
