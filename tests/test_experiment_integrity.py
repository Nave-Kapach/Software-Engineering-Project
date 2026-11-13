"""Small isolated audits of experiment validity, random streams and calibration."""

from collections import Counter, defaultdict
import csv
from dataclasses import asdict, fields, replace
import inspect
import json
import math
from pathlib import Path
import random
import statistics
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fairtask import experiments, PSProblem, solve_ps
from fairtask.data_loaders import LoadedDataset, load_nyc311_dataset
from fairtask.interfaces import AllocationRequest
from fairtask.simulator.simulator import ArrivalEvent, EventSimulator


POLICIES = ("SIM-F(PS)", "GTW", "GWU")
SEEDS = tuple(range(100, 110))
ARRIVALS = tuple((i / 10, f"r{i:02}", "A") for i in range(12))


@pytest.fixture
def problem():
    return PSProblem(
        workers=("w1", "w2"), task_types=("A",), arrival_rates={"A": 1.0},
        service_rates={("w1", "A"): 2.0, ("w2", "A"): 2.0},
        qualifications=frozenset({("w1", "A"), ("w2", "A")}),
    )


@pytest.fixture
def captured(monkeypatch):
    instances = []
    caller_random_state = random.getstate()

    class CapturedSimulator(EventSimulator):
        def __init__(self, problem, policy):
            super().__init__(problem, policy)
            assert self.clock == 0 and not self.events and not self.completed_tasks_log
            self.decisions = []

            def choose_worker(request, context):
                worker = policy.choose_worker(request, context)
                self.decisions.append((request, context, worker))
                return worker

            self.policy = SimpleNamespace(choose_worker=choose_worker)
            instances.append(self)

    monkeypatch.setattr(experiments, "EventSimulator", CapturedSimulator)
    yield instances
    random.setstate(caller_random_state)


def without_runtime(metrics):
    values = asdict(metrics)
    values.pop("runtime_seconds")
    return values


@pytest.fixture
def small_pipeline(monkeypatch, problem):
    config = experiments.ExperimentConfig("audit", "small", 0.75, 1.0, 1.0)
    loaded = LoadedDataset(problem, ARRIVALS, "fixture.csv", 1.1)
    loader = Mock(return_value=loaded)
    monkeypatch.setattr(experiments, "build_default_experiment_grid", lambda: [config])
    monkeypatch.setattr(experiments, "load_nyc311_dataset", loader)
    return config, loaded, loader


@pytest.mark.parametrize("policy", POLICIES)
def test_fixed_seed_replays_decisions_services_and_metrics(problem, captured, policy):
    result = solve_ps(problem)
    first = experiments.run_single_trial(problem, ARRIVALS, policy, 100, result, measurement_horizon=1.1)
    experiments.run_single_trial(problem, ARRIVALS, "GWU", 999, result, measurement_horizon=1.1)
    replay = experiments.run_single_trial(problem, ARRIVALS, policy, 100, result, measurement_horizon=1.1)
    assert first.is_valid and replay.is_valid
    assert without_runtime(first) == without_runtime(replay)
    assert captured[0].decisions == captured[2].decisions
    assert captured[0].completed_tasks_log == captured[2].completed_tasks_log
    assert captured[0] is not captured[2]
    assert captured[0].operator_states is not captured[2].operator_states
    assert captured[0].policy is not captured[2].policy


@pytest.mark.parametrize("policy", POLICIES)
def test_ten_seeds_change_actual_service_samples_not_just_seed_labels(problem, captured, policy):
    result = solve_ps(problem)
    samples_by_run = []
    for seed in SEEDS:
        metrics = experiments.run_single_trial(problem, ARRIVALS, policy, seed, result, measurement_horizon=1.1)
        assert metrics.is_valid and metrics.completed_tasks == len(ARRIVALS)
        samples_by_run.append(tuple(
            (log.task_id, log.start_service_time, log.end_service_time)
            for log in captured[-1].completed_tasks_log
        ))
    assert len(set(samples_by_run)) == 10
    assert len({id(sim) for sim in captured}) == 10


@pytest.mark.parametrize("policy", POLICIES)
def test_service_rng_is_reseeded_and_uses_the_selected_worker_rate(monkeypatch, problem, policy):
    problem = replace(problem, service_rates={("w1", "A"): 2.0, ("w2", "A"): 5.0})
    native_sample = random.expovariate
    samples = []

    def record_sample(rate):
        duration = native_sample(rate)
        samples.append((rate, duration))
        return duration

    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", record_sample)
    initial_state = random.getstate()
    try:
        for seed in (100, 101):
            samples.clear()
            metrics = experiments.run_single_trial(problem, ARRIVALS, policy, seed, measurement_horizon=1.1)
            assert metrics.is_valid and len(samples) == len(ARRIVALS)
            expected_rng = random.Random(seed)
            assert all(rate in (2.0, 5.0) and duration == expected_rng.expovariate(rate)
                       for rate, duration in samples)
    finally:
        random.setstate(initial_state)


@pytest.mark.parametrize("policy", ("GTW", "GWU"))
def test_greedy_decisions_have_no_seed_randomness_when_services_are_fixed(
    monkeypatch, problem, captured, policy,
):
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", lambda rate: 0.5)
    metrics = [experiments.run_single_trial(
        problem, ARRIVALS, policy, seed, measurement_horizon=1.1,
    ) for seed in (100, 101)]
    assert without_runtime(metrics[0]) == without_runtime(metrics[1])
    assert captured[0].decisions == captured[1].decisions


def test_simf_has_routing_randomness_even_when_services_are_fixed(monkeypatch, problem, captured):
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", lambda rate: 2.0)
    result = solve_ps(problem)  # Symmetry requires positive mass on both workers.
    for seed in SEEDS:
        experiments.run_single_trial(problem, ARRIVALS, "SIM-F(PS)", seed, result, measurement_horizon=1.1)
    routes = {tuple(worker for _, _, worker in sim.decisions) for sim in captured}
    assert len(routes) > 1


@pytest.mark.parametrize("policy", POLICIES)
def test_future_arrival_changes_do_not_change_earlier_online_decisions(problem, captured, policy):
    prefix = ARRIVALS[:6]
    first = prefix + ((10.0, "tail-one", "A"),)
    second = prefix + ((20.0, "tail-two", "A"), (21.0, "tail-three", "A"))
    result = solve_ps(problem)
    for arrivals in (first, second):
        experiments.run_single_trial(problem, arrivals, policy, 100, result, measurement_horizon=22.0)
    assert captured[0].decisions[:6] == captured[1].decisions[:6]
    for _, context, _ in captured[0].decisions:
        assert {field.name for field in fields(context)} == {"now", "operators"}
        for snapshot in context.operators:
            assert {field.name for field in fields(snapshot)} == {
                "worker_id", "is_free", "busy_time", "queued_task_types",
                "current_task_type", "elapsed_service",
            }


def test_small_pipeline_shares_inputs_and_exports_means_sample_stds_and_metadata(
    monkeypatch, tmp_path, small_pipeline, captured,
):
    config, loaded, loader = small_pipeline
    original = experiments.run_single_trial
    calls = []

    def observe(problem, arrivals, policy_name, seed, ps_result, *, measurement_horizon):
        calls.append((problem, arrivals, ps_result, policy_name, seed))
        return original(problem, arrivals, policy_name, seed, ps_result, measurement_horizon=measurement_horizon)

    monkeypatch.setattr(experiments, "run_single_trial", observe)
    raw, summary = experiments.run_all_experiments("fixture.csv", tmp_path, seeds=(100, 101))
    assert loader.call_count == 1
    assert len(raw) == 6 and len(summary) == 3
    assert all(p is loaded.problem and arrivals is loaded.arrivals and ps is calls[0][2]
               for p, arrivals, ps, _, _ in calls)
    assert [(policy, seed) for _, _, _, policy, seed in calls] == [
        (policy, seed) for policy in POLICIES for seed in (100, 101)
    ]
    assert loaded.arrivals == ARRIVALS
    assert len({id(sim) for sim in captured}) == 6
    for sim in captured:
        assert Counter(log.task_id for log in sim.completed_tasks_log) == Counter(r[1] for r in ARRIVALS)
        assert not sim.events
        assert all(not state.queue and state.current_task is None and state.is_free
                   for state in sim.operator_states.values())
    metadata = json.loads((tmp_path / "experiment_metadata.json").read_text(encoding="utf-8"))
    assert metadata["seeds"] == [100, 101] and metadata["policies"] == list(POLICIES)
    assert metadata["dataset"] == "fixture.csv"
    assert all(metadata["configs"][0][key] == value for key, value in asdict(config).items())
    assert metadata["configs"][0]["measurement_end"] == loaded.horizon_hours
    for row in summary:
        trials = [trial for trial in raw if trial["policy"] == row["policy"]]
        assert row["num_seeds"] == 2
        for raw_key, summary_key in [
            ("fair_s", "fair_s"), ("fair_t", "fair_t"),
            ("mean_wait_hours", "mean_wait_hours"), ("utilization_spread", "util_spread"),
            ("total_time", "total_time"), ("runtime_ms", "runtime_ms"),
        ]:
            values = [trial[raw_key] for trial in trials]
            # Raw export rounds before these comparisons; aggregation uses full precision.
            tolerance = 1e-4 if raw_key == "runtime_ms" else 2e-6
            assert row[f"{summary_key}_mean"] == pytest.approx(statistics.mean(values), abs=tolerance)
            assert row[f"{summary_key}_std"] == pytest.approx(statistics.stdev(values), abs=tolerance)
    for name, expected_count in [("raw_trials.csv", 6), ("summary_metrics.csv", 3)]:
        with (tmp_path / name).open(encoding="utf-8", newline="") as handle:
            assert len(list(csv.DictReader(handle))) == expected_count


def test_small_pipeline_default_runs_ten_real_trials_per_policy(tmp_path, small_pipeline):
    raw, summary = experiments.run_all_experiments("fixture.csv", tmp_path)
    assert len(raw) == 30 and len(summary) == 3
    for policy in POLICIES:
        trials = [row for row in raw if row["policy"] == policy]
        assert [row["seed"] for row in trials] == list(SEEDS)
        assert len({row["total_time"] for row in trials}) == 10
        aggregate = next(row for row in summary if row["policy"] == policy)
        assert aggregate["num_seeds"] == 10
        assert aggregate["total_time_std"] > 0


def test_small_pipeline_export_replays_except_wall_clock_runtime(tmp_path, small_pipeline):
    outputs = [experiments.run_all_experiments(
        "fixture.csv", tmp_path / name, seeds=(100, 101),
    ) for name in ("first", "replay")]
    for first_rows, replay_rows in zip(outputs[0], outputs[1]):
        omit_runtime = lambda row: {key: value for key, value in row.items() if not key.startswith("runtime_")}
        assert [omit_runtime(row) for row in first_rows] == [omit_runtime(row) for row in replay_rows]
    assert (tmp_path / "first" / "experiment_metadata.json").read_bytes() == (
        tmp_path / "replay" / "experiment_metadata.json"
    ).read_bytes()


@pytest.mark.parametrize("nan_values", [False, True])
def test_invalid_result_aborts_before_summary_or_export(
    monkeypatch, tmp_path, small_pipeline, nan_values,
):
    original = experiments.run_single_trial

    def invalid_trial(*args, **kwargs):
        metrics = original(*args, **kwargs)
        return replace(metrics, is_valid=False, validation_errors=("injected invalid log",),
                       fair_s=math.nan if nan_values else metrics.fair_s)

    monkeypatch.setattr(experiments, "run_single_trial", invalid_trial)
    mean = Mock(side_effect=AssertionError("Invalid run reached aggregation"))
    monkeypatch.setattr(experiments.statistics, "mean", mean)
    with pytest.raises(RuntimeError, match="SIM-F.*seed=100.*injected invalid log"):
        experiments.run_all_experiments("fixture.csv", tmp_path, seeds=(100, 101))
    mean.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("metric,value", [("fair_s", math.nan), ("fair_t", math.inf), ("runtime_seconds", math.nan)])
def test_nonfinite_result_never_enters_summary_even_if_valid_flag_is_wrong(
    monkeypatch, tmp_path, small_pipeline, metric, value,
):
    original = experiments.run_single_trial

    def nonfinite_trial(*args, **kwargs):
        return replace(original(*args, **kwargs), **{metric: value})

    monkeypatch.setattr(experiments, "run_single_trial", nonfinite_trial)
    with pytest.raises(RuntimeError, match="SIM-F.*seed=100.*finite"):
        experiments.run_all_experiments("fixture.csv", tmp_path, seeds=(100, 101))
    assert list(tmp_path.iterdir()) == []


def test_finite_valid_logs_with_overflowed_fair_t_are_rejected(monkeypatch, tmp_path):
    problem = PSProblem(
        workers=("w",), task_types=("slow", "fast"),
        arrival_rates={"slow": 0.1, "fast": 0.1},
        service_rates={("w", "slow"): 1.0, ("w", "fast"): 1e308},
        qualifications=frozenset({("w", "slow"), ("w", "fast")}),
    )
    loaded = LoadedDataset(problem, ((0.0, "active", "slow"), (1.0, "waiting", "fast")), "fixture.csv", 1.0)
    config = experiments.ExperimentConfig("audit", "overflow", 0.75, 1.0, 1.0)
    monkeypatch.setattr(experiments, "build_default_experiment_grid", lambda: [config])
    monkeypatch.setattr(experiments, "load_nyc311_dataset", lambda *args, **kwargs: loaded)
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", lambda rate: 4.0 if rate == 1.0 else 0.0)
    with pytest.raises(RuntimeError, match="SIM-F.*seed=100.*finite"):
        experiments.run_all_experiments("fixture.csv", tmp_path, seeds=(100,))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("defect", [
    "unknown-id", "duplicate-id", "arrival-metadata", "pending-event", "queued-task", "active-task", "busy-flag",
])
def test_trial_detects_completion_correspondence_and_final_state_corruption(monkeypatch, problem, defect):
    class CorruptSimulator(EventSimulator):
        def run(self, arrivals):
            super().run(arrivals)
            if defect == "unknown-id":
                self.completed_tasks_log[0] = replace(self.completed_tasks_log[0], task_id="unknown")
            elif defect == "duplicate-id":
                self.completed_tasks_log[1] = replace(self.completed_tasks_log[1], task_id=self.completed_tasks_log[0].task_id)
            elif defect == "arrival-metadata":
                index = next(i for i, log in enumerate(self.completed_tasks_log) if log.arrival_time > 0)
                self.completed_tasks_log[index] = replace(self.completed_tasks_log[index], arrival_time=0.0)
            elif defect == "pending-event":
                self.events.append(ArrivalEvent(self.clock + 1, "unexpected", "A"))
            else:
                state = self.operator_states["w1"]
                request = AllocationRequest("unfinished", "A", 0.0)
                if defect == "queued-task":
                    state.queue.append(request)
                elif defect == "active-task":
                    state.current_task = request
                    state.is_free = False
                else:
                    state.is_free = False

    monkeypatch.setattr(experiments, "EventSimulator", CorruptSimulator)
    metrics = experiments.run_single_trial(problem, ARRIVALS, "GTW", 100, measurement_horizon=1.1)
    assert not metrics.is_valid
    assert metrics.validation_errors


@pytest.mark.parametrize("seeds", [(), (100, 100), tuple([100] * 10), (-1,), (True,), (1.5,), ("100",)])
def test_invalid_or_repeated_seeds_are_rejected_before_trials(monkeypatch, tmp_path, small_pipeline, seeds):
    trial = Mock(side_effect=AssertionError("Invalid seed collection started a trial"))
    monkeypatch.setattr(experiments, "run_single_trial", trial)
    with pytest.raises(ValueError, match="seed"):
        experiments.run_all_experiments("fixture.csv", tmp_path, seeds=seeds)
    trial.assert_not_called()


def test_duplicate_seed_does_not_count_as_two_actual_replications(tmp_path, small_pipeline):
    with pytest.raises(ValueError, match="seed"):
        experiments.run_all_experiments("fixture.csv", tmp_path, seeds=(100, 100))


def test_default_trial_count_and_one_variable_at_a_time_grid():
    default_seeds = inspect.signature(experiments.run_all_experiments).parameters["seeds"].default
    assert len(default_seeds) >= 10 and len(set(default_seeds)) == len(default_seeds)
    groups = defaultdict(list)
    for config in experiments.build_default_experiment_grid():
        groups[config.experiment_group].append(config)
    assert len(groups) == 3
    for group, variable in [
        ("1_system_load", "target_load"), ("2_skill_overlap", "skill_overlap"),
        ("3_speed_heterogeneity", "speed_heterogeneity"),
    ]:
        configs = groups[group]
        assert len(configs) == 3 and len({getattr(config, variable) for config in configs}) == 3
        for fixed in {"target_load", "skill_overlap", "speed_heterogeneity"} - {variable}:
            assert len({getattr(config, fixed) for config in configs}) == 1


@pytest.mark.parametrize("group,expected", [
    ("1_system_load", (0.55, 0.75, 0.90)),
    ("2_skill_overlap", (0.25, 0.75, 1.0)),
    ("3_speed_heterogeneity", (1.0, 1.75, 2.5)),
])
def test_bundled_dataset_calibration_changes_intended_variable_without_changing_arrivals(group, expected):
    path = Path(__file__).resolve().parents[1] / "data" / "nyc_311_sample.csv"
    loaded_configs = []
    measured = []
    for config in experiments.build_default_experiment_grid():
        if config.experiment_group != group:
            continue
        loaded = load_nyc311_dataset(
            path, top_k_types=config.top_k_types, num_workers=config.num_workers,
            target_load=config.target_load, skill_overlap=config.skill_overlap,
            speed_heterogeneity=config.speed_heterogeneity, max_requests=config.max_requests,
        )
        problem = loaded.problem
        rates = {worker: next(rate for (w, _), rate in problem.service_rates.items() if w == worker)
                 for worker in problem.workers}
        if group == "1_system_load":
            measured.append(sum(problem.arrival_rates.values()) / sum(rates.values()))
        elif group == "2_skill_overlap":
            measured.append(len(problem.qualifications) / (len(problem.workers) * len(problem.task_types)))
        else:
            measured.append(max(rates.values()) / min(rates.values()))
        assert solve_ps(problem).status is experiments.SolveStatus.OPTIMAL
        assert len(loaded.arrivals) == 400 and len(set(r[1] for r in loaded.arrivals)) == 400
        loaded_configs.append(loaded)
    assert measured == pytest.approx(expected)
    assert all(loaded.arrivals == loaded_configs[0].arrivals for loaded in loaded_configs)
    assert all(loaded.horizon_hours == loaded_configs[0].horizon_hours for loaded in loaded_configs)


def test_preprocessing_replays_creation_trace_and_does_not_use_closed_dates(tmp_path):
    rows = [
        ["late", "2025-10-01T02:00:00", "unused", "A"],
        ["early", "2025-10-01T00:00:00", "unused", "B"],
        ["middle", "2025-10-01T01:00:00", "unused", "A"],
        ["rare", "2025-10-01T03:00:00", "unused", "C"],
        ["missing-time", "", "unused", "A"],
        ["bad-time", "invalid", "unused", "A"],
        ["missing-type", "2025-10-01T00:30:00", "unused", ""],
    ]
    loaded = []
    for index, closed_date in enumerate(("not-a-date", "2099-01-01T00:00:00")):
        path = tmp_path / f"trace-{index}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["unique_key", "created_date", "closed_date", "complaint_type"])
            writer.writerows([key, created, closed_date, task_type] for key, created, _, task_type in rows)
        loaded.append(load_nyc311_dataset(path, top_k_types=2, max_requests=2))
    assert loaded[0].arrivals == loaded[1].arrivals == ((0.0, "early", "B"), (1.0, "middle", "A"))
    assert loaded[0].horizon_hours == loaded[1].horizon_hours == 1.0
    assert loaded[0].problem == loaded[1].problem
