from fairtask.model import PSProblem
from fairtask.interfaces import AllocationPolicy, AllocationRequest, AllocationContext
import random

class GTWPolicy(AllocationPolicy):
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
        min_expected_wait = float('inf')

        for op in qualified_workers:
            expected_wait = 0.0
            
            if not op.is_free and op.current_task_type:
                expected_wait += 1.0 / self.problem.service_rates[(op.worker_id, op.current_task_type)]
                
            for q_type in op.queued_task_types:
                expected_wait += 1.0 / self.problem.service_rates[(op.worker_id, q_type)]
                
            if expected_wait < min_expected_wait:
                min_expected_wait = expected_wait
                best_worker = op.worker_id
            elif expected_wait == min_expected_wait:
                # Tie-breaking logic (could use rng or alphabetic, using alphabetic here for determinism)
                if best_worker is None or op.worker_id < best_worker:
                    best_worker = op.worker_id
                    
        return best_worker
