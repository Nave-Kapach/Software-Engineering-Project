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
* **FAIR-T (Wait Times):** Use `log.start_service_time - log.arrival_time` for each task in `sim.completed_tasks_log`. Group by `task_type` to find the maximum expected wait time.
* **FAIR-S (Utilization):** Iterate over `sim.operator_states`. Each worker's total active service time is stored in `state.busy_time_total`. Divide this by `sim.clock` (total simulation time) to find utilization, then take the maximum across all workers.

## Next Steps
1. **Coordinate Base Commit:** I need to branch off a synchronized commit. Let's agree on the base history before I open PR #2 for these files.
2. **SIM-F Integration:** Once Member A completes the SIM-F algorithm, it can simply inherit `AllocationPolicy` and be passed into `EventSimulator` seamlessly.