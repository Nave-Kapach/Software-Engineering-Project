from fairtask.model import PSProblem
from fairtask.interfaces import AllocationPolicy, AllocationRequest, AllocationContext
import random

class GWUPolicy(AllocationPolicy):
    def __init__(self, problem: PSProblem, rng: random.Random):
        self.problem = problem
        self.rng = rng

    def choose_worker(self, request: AllocationRequest, context: AllocationContext) -> str:
        qualified_workers = [
            op for op in context.operators
            if (op.worker_id, request.task_type) in self.problem.qualifications
        ]
        
        if not qualified_workers:
            raise RuntimeError(f"No qualified worker for task {request.task_type}")

        best_worker = None
        min_utilization = float('inf')

        for op in qualified_workers:
            utilization = op.busy_time / context.now if context.now > 0 else 0.0
            
            if utilization < min_utilization:
                min_utilization = utilization
                best_worker = op.worker_id
            elif utilization == min_utilization:
                if best_worker is None or op.worker_id < best_worker:
                    best_worker = op.worker_id
                    
        return best_worker
