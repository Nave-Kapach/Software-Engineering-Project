from fairtask.model import PSProblem
from fairtask.interfaces import AllocationRequest, OperatorSnapshot, AllocationContext, AllocationPolicy
from dataclasses import dataclass
import heapq
import random
from typing import List, Dict, Optional, Tuple

@dataclass
class Event:
    time: float
    
    def __lt__(self, other):
        # Base tie-breaking implemented in subclasses
        pass

@dataclass
class CompletionEvent(Event):
    worker_id: str
    task_id: str
    
    def __lt__(self, other):
        if self.time != other.time:
            return self.time < other.time
        # CompletionEvent must be processed before ArrivalEvent
        if isinstance(other, ArrivalEvent):
            return True
        if isinstance(other, CompletionEvent):
            return (self.worker_id, self.task_id) < (other.worker_id, other.task_id)
        return False

@dataclass
class ArrivalEvent(Event):
    task_id: str
    task_type: str
    
    def __lt__(self, other):
        if self.time != other.time:
            return self.time < other.time
        if isinstance(other, CompletionEvent):
            return False
        if isinstance(other, ArrivalEvent):
            return self.task_id < other.task_id
        return False

@dataclass
class TaskLog:
    task_id: str
    task_type: str
    worker_id: str
    arrival_time: float
    start_service_time: float
    end_service_time: float

@dataclass
class OperatorState:
    is_free: bool = True
    queue: List[AllocationRequest] = None
    current_task: Optional[AllocationRequest] = None
    busy_time_total: float = 0.0
    current_task_start_time: float = 0.0
    
    def __post_init__(self):
        if self.queue is None:
            self.queue = []

class EventSimulator:
    def __init__(self, problem: PSProblem, policy: AllocationPolicy):
        self.problem = problem
        self.policy = policy
        self.clock = 0.0
        self.events: List[Event] = []
        self.operator_states: Dict[str, OperatorState] = {
            worker_id: OperatorState() for worker_id in self.problem.workers
        }
        self.completed_tasks_log: List[TaskLog] = []

    def run(self, initial_arrivals: List[Tuple[float, str, str]]):
        for arrival_time, task_id, task_type in initial_arrivals:
            heapq.heappush(self.events, ArrivalEvent(time=arrival_time, task_id=task_id, task_type=task_type))

        while self.events:
            event = heapq.heappop(self.events)
            self.clock = event.time
            
            if isinstance(event, ArrivalEvent):
                self._handle_arrival(event)
            elif isinstance(event, CompletionEvent):
                self._handle_completion(event)

    def _handle_arrival(self, event: ArrivalEvent):
        request = AllocationRequest(
            request_id=event.task_id,
            task_type=event.task_type,
            arrival_time=event.time
        )
        
        snapshots = []
        for worker_id, state in self.operator_states.items():
            elapsed_service = 0.0
            if not state.is_free:
                elapsed_service = self.clock - state.current_task_start_time
                
            queued_types = tuple(req.task_type for req in state.queue)
            current_type = state.current_task.task_type if state.current_task else None
                
            snapshots.append(OperatorSnapshot(
                worker_id=worker_id,
                is_free=state.is_free,
                busy_time=state.busy_time_total,
                queued_task_types=queued_types,
                current_task_type=current_type,
                elapsed_service=elapsed_service
            ))
            
        context = AllocationContext(now=self.clock, operators=tuple(snapshots))
        chosen_worker = self.policy.choose_worker(request, context)
        
        self.operator_states[chosen_worker].queue.append(request)
        
        if self.operator_states[chosen_worker].is_free:
            self._start_service(chosen_worker)

    def _start_service(self, worker_id: str):
        state = self.operator_states[worker_id]
        request = state.queue.pop(0)
        
        state.is_free = False
        state.current_task = request
        state.current_task_start_time = self.clock
        
        rate = self.problem.service_rates[(worker_id, request.task_type)]
        duration = random.expovariate(rate)
        
        heapq.heappush(self.events, CompletionEvent(
            time=self.clock + duration,
            worker_id=worker_id,
            task_id=request.request_id
        ))

    def _handle_completion(self, event: CompletionEvent):
        state = self.operator_states[event.worker_id]
        completed_request = state.current_task
        
        self.completed_tasks_log.append(TaskLog(
            task_id=event.task_id,
            task_type=completed_request.task_type,
            worker_id=event.worker_id,
            arrival_time=completed_request.arrival_time,
            start_service_time=state.current_task_start_time,
            end_service_time=self.clock
        ))
        
        state.busy_time_total += (self.clock - state.current_task_start_time)
        state.current_task = None
        
        if state.queue:
            self._start_service(event.worker_id)
        else:
            state.is_free = True
