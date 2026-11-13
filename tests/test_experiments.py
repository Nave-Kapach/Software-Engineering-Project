"""Deterministic window propagation and export checks; no dataset experiments."""

import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from types import SimpleNamespace

import pytest

from fairtask import experiments
from fairtask.data_loaders import load_nyc311_dataset
from fairtask.metrics import FAIR_S_DEFINITION, compute_metrics
from fairtask.model import PSProblem
from fairtask.optimization import SolveStatus
from fairtask.simulator.simulator import TaskLog


@pytest.fixture
def problem():
    return PSProblem(
        workers=("w1",), task_types=("A",), arrival_rates={"A": 0.1},
        service_rates={("w1", "A"): 1.0},
        qualifications=frozenset({("w1", "A")}),
    )


@pytest.mark.parametrize("policy", ["SIM-F(PS)", "GTW", "GWU"])
def test_single_trial_drains_tasks_but_measures_only_explicit_window(monkeypatch, problem, policy):
    monkeypatch.setattr("fairtask.simulator.simulator.random.expovariate", lambda rate: 2.0)
    metrics = experiments.run_single_trial(
        problem, [(0.0, "first", "A"), (1.0, "last", "A")],
        policy_name=policy, seed=42, measurement_horizon=1.5,
    )

    assert metrics.is_valid
    assert metrics.completed_tasks == 2
    assert metrics.uncompleted_tasks == 0
    assert metrics.total_time == 4.0
    assert metrics.measurement_end == metrics.measurement_duration == 1.5
    assert metrics.fair_s == 1.0
    assert metrics.fair_t == pytest.approx(0.5)  # includes task starting after H


def test_exports_record_shared_dataset_horizon_for_every_policy_and_seed(monkeypatch, tmp_path, problem):
    configs = [
        experiments.ExperimentConfig("load", "low", 0.5, 1.0, 1.0),
        experiments.ExperimentConfig("load", "high", 0.9, 1.0, 1.0),
    ]
    horizons = {0.5: 7.25, 0.9: 10.125}
    monkeypatch.setattr(experiments, "build_default_experiment_grid", lambda: configs)
    monkeypatch.setattr(
        experiments, "load_nyc311_dataset",
        lambda path, **kwargs: SimpleNamespace(
            problem=problem, arrivals=((0.0, "only", "A"),),
            horizon_hours=horizons[kwargs["target_load"]],
        ),
    )
    monkeypatch.setattr(
        experiments, "solve_ps",
        lambda problem: SimpleNamespace(status=SolveStatus.OPTIMAL, z=0.5),
    )
    calls = []

    def fixture_trial(problem, arrivals, policy_name, seed, ps_result, *, measurement_horizon):
        calls.append((policy_name, seed, measurement_horizon))
        # Completed interval crosses H; different seeds give different drain ends.
        end = measurement_horizon + seed
        sim = SimpleNamespace(
            completed_tasks_log=[TaskLog("only", "A", "w1", 0.0, 0.0, end)], clock=end,
        )
        return compute_metrics(
            problem, sim, policy_name=policy_name, total_arrivals=len(arrivals),
            measurement_horizon=measurement_horizon,
        )

    monkeypatch.setattr(experiments, "run_single_trial", fixture_trial)
    raw, summary = experiments.run_all_experiments(
        csv_path="unused-fixture.csv", output_dir=tmp_path, seeds=(11, 22),
    )

    assert calls == [
        (policy, seed, horizon)
        for horizon in (7.25, 10.125)
        for policy in ("SIM-F(PS)", "GTW", "GWU")
        for seed in (11, 22)
    ]
    assert len(raw) == 12 and len(summary) == 6
    for filename, expected_count in [("raw_trials.csv", 12), ("summary_metrics.csv", 6)]:
        with (tmp_path / filename).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == expected_count
        for row in rows:
            horizon = horizons[float(row["target_load"])]
            assert float(row["measurement_start"]) == 0.0
            assert float(row["measurement_end"]) == float(row["measurement_duration"]) == horizon
            assert row["time_unit"] == problem.time_unit
            assert row["fair_s_definition"] == FAIR_S_DEFINITION
            if filename == "raw_trials.csv":
                assert float(row["total_time"]) == horizon + int(row["seed"])
                assert float(row["fair_s"]) == 1.0
            else:
                assert float(row["total_time_mean"]) == pytest.approx(horizon + 16.5)
                assert float(row["fair_s_mean"]) == 1.0

    metadata = json.loads((tmp_path / "experiment_metadata.json").read_text(encoding="utf-8"))
    assert metadata["fair_s_definition"] == FAIR_S_DEFINITION
    assert metadata["measurement_window_source"] == "LoadedDataset.horizon_hours"
    for cfg in metadata["configs"]:
        horizon = horizons[cfg["target_load"]]
        assert cfg["measurement_start"] == 0.0
        assert cfg["measurement_end"] == cfg["measurement_duration"] == horizon
        assert cfg["fair_s_definition"] == FAIR_S_DEFINITION
        assert cfg["time_unit"] == problem.time_unit


@pytest.fixture
def metadata_export(monkeypatch, tmp_path):
    dataset = tmp_path / "metadata-fixture.csv"
    with dataset.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["unique_key", "created_date", "closed_date", "complaint_type"])
        writer.writerows([
            (f"r{i}", f"2025-10-01T{i:02}:00:00", "unused", "ABCD"[i % 4])
            for i in range(8)
        ])
    config = experiments.ExperimentConfig(
        "metadata", "rounded-skills", 0.25, 0.35, 1.75,
        num_workers=4, top_k_types=4, max_requests=6,
    )
    monkeypatch.setattr(experiments, "build_default_experiment_grid", lambda: [config])
    solved = []
    original_solve = experiments.solve_ps

    def capture_solution(problem):
        result = original_solve(problem)
        solved.append(result)
        return result

    monkeypatch.setattr(experiments, "solve_ps", capture_solution)
    out = tmp_path / "outputs"
    raw, summary = experiments.run_all_experiments(dataset, out, seeds=(100, 101))
    loaded = load_nyc311_dataset(
        dataset, num_workers=4, top_k_types=4, max_requests=6,
        target_load=0.25, skill_overlap=0.35, speed_heterogeneity=1.75,
    )
    metadata = json.loads((out / "experiment_metadata.json").read_text(encoding="utf-8"))
    return dataset, loaded, solved[0], metadata, raw, summary


def test_export_identifies_environment_dataset_and_dirty_sources(metadata_export):
    dataset, _, _, metadata, raw, summary = metadata_export
    assert len(raw) == 6 and len(summary) == 3
    # Existing metadata stays intact while provenance fields are added.
    assert metadata["dataset"] == str(dataset)
    assert metadata["seeds"] == [100, 101]
    assert metadata["policies"] == ["SIM-F(PS)", "GTW", "GWU"]
    assert metadata["fair_s_definition"] == FAIR_S_DEFINITION
    assert metadata["dataset_fingerprint"] == {
        "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "error": None,
    }
    environment = metadata["environment"]
    assert environment["python_version"] == platform.python_version()
    assert environment["dependencies"] == {
        "numpy": experiments.np.__version__, "scipy": experiments.scipy.__version__,
    }
    root = Path(experiments.__file__).resolve().parents[2]
    for relative in ("src/fairtask/experiments.py", "src/fairtask/simulator/simulator.py",
                     "src/fairtask/policies.py", "src/fairtask/policies/gtw_policy.py",
                     "src/fairtask/policies/gwu_policy.py", "src/fairtask/metrics.py", "pyproject.toml"):
        assert metadata["source_fingerprints"][relative] == {
            "sha256": hashlib.sha256((root / relative).read_bytes()).hexdigest(), "error": None,
        }
    assert metadata["execution_assumptions"]["execution_mode"].startswith("sequential")
    assert "not keyed by request ID" in metadata["execution_assumptions"]["pairing"]
    assert metadata["git"]["error"] is None
    assert len(metadata["git"]["head"]) in (40, 64)
    assert isinstance(metadata["git"]["dirty"], bool)


def test_export_records_effective_model_and_exact_ps_distribution(metadata_export):
    _, loaded, result, metadata, _, _ = metadata_export
    config = metadata["configs"][0]
    assert config["skill_overlap"] == 0.35 and config["max_requests"] == 6
    effective = config["effective"]
    assert effective["num_requests"] == 6
    assert effective["num_workers"] == effective["num_task_types"] == 4
    assert effective["workers"] == list(loaded.problem.workers)
    assert effective["task_types"] == list(loaded.problem.task_types)
    assert effective["qualification_density"] == 0.25
    assert set(effective["skills_per_worker"].values()) == {1}
    assert effective["global_load"] == pytest.approx(0.25)
    assert effective["speed_ratio"] == pytest.approx(1.75)
    assert {tuple(edge) for edge in effective["qualification_edges"]} == loaded.problem.qualifications
    assert effective["arrival_rates"] == dict(loaded.problem.arrival_rates)
    assert {(item["worker_id"], item["task_type"]): item["rate"]
            for item in effective["service_rates"]} == dict(loaded.problem.service_rates)
    trace = json.dumps(loaded.arrivals, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    assert effective["arrival_trace_sha256"] == hashlib.sha256(trace.encode("utf-8")).hexdigest()
    solution = config["ps_solution"]
    assert solution["status"] == result.status.value == "optimal"
    assert solution["objective_z"] == result.z
    assert {(item["worker_id"], item["task_type"]): item["probability"]
            for item in solution["probabilities"]} == dict(result.probabilities)
    assert solution["workloads"] == dict(result.workloads)
    assert solution["stability_margin"] == result.stability_margin
    assert solution["strictly_stable"] == result.strictly_stable
    assert solution["validation_tolerance"] == result.validation_tolerance


@pytest.mark.parametrize("dirty", [False, True])
def test_git_snapshot_uses_only_read_only_commands_without_optional_locks(monkeypatch, tmp_path, dirty):
    commands = []

    def git_command(command, **kwargs):
        commands.append(command)
        assert command[:4] == ["git", "--no-optional-locks", "-C", str(tmp_path)]
        assert kwargs == {"capture_output": True, "text": True, "check": True, "timeout": 5}
        return SimpleNamespace(stdout="a" * 40 if command[4] == "rev-parse" else (" M tracked.py\n?? new.py\n" if dirty else ""))

    monkeypatch.setattr(experiments.subprocess, "run", git_command)
    assert experiments._git_metadata(tmp_path) == {"head": "a" * 40, "dirty": dirty, "error": None}
    assert [command[4:] for command in commands] == [
        ["rev-parse", "HEAD"], ["status", "--porcelain", "--untracked-files=normal"],
    ]


@pytest.mark.parametrize("error", [
    FileNotFoundError("Git unavailable"),
    subprocess.CalledProcessError(128, "git"),
    subprocess.TimeoutExpired("git", 5),
])
def test_unavailable_git_is_unknown_not_clean(monkeypatch, tmp_path, error):
    def unavailable(*args, **kwargs):
        raise error

    monkeypatch.setattr(experiments.subprocess, "run", unavailable)
    snapshot = experiments._git_metadata(tmp_path)
    assert snapshot["head"] is None and snapshot["dirty"] is None
    assert snapshot["error"]


def test_git_status_failure_preserves_known_head_but_not_a_clean_claim(monkeypatch, tmp_path):
    def git_command(command, **kwargs):
        if command[4] == "rev-parse":
            return SimpleNamespace(stdout="a" * 40)
        raise subprocess.CalledProcessError(128, command)

    monkeypatch.setattr(experiments.subprocess, "run", git_command)
    snapshot = experiments._git_metadata(tmp_path)
    assert snapshot["head"] == "a" * 40 and snapshot["dirty"] is None
    assert snapshot["error"]


def test_unavailable_fingerprint_is_explicit(tmp_path):
    snapshot = experiments._fingerprint(tmp_path / "missing.csv")
    assert snapshot["sha256"] is None and snapshot["error"]


def test_source_fingerprint_changes_even_when_head_is_unchanged(monkeypatch, tmp_path):
    package = tmp_path / "src" / "fairtask"
    package.mkdir(parents=True)
    module = package / "experiments.py"
    module.write_text("# first local implementation\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("# fixture\n", encoding="utf-8")
    monkeypatch.setattr(experiments, "__file__", str(module))
    monkeypatch.setattr(experiments, "_git_metadata", lambda root: {"head": "a" * 40, "dirty": True, "error": None})
    first = experiments._reproducibility_metadata(tmp_path / "missing.csv")
    module.write_text("# different uncommitted implementation\n", encoding="utf-8")
    second = experiments._reproducibility_metadata(tmp_path / "missing.csv")
    assert first["git"] == second["git"]
    assert first["source_fingerprints"]["src/fairtask/experiments.py"] != second["source_fingerprints"]["src/fairtask/experiments.py"]


def test_unavailable_ps_fields_and_nonuniform_worker_speed_remain_unknown():
    problem = PSProblem(
        workers=("w",), task_types=("A", "B"), arrival_rates={"A": 0.1, "B": 0.1},
        service_rates={("w", "A"): 1.0, ("w", "B"): 2.0},
        qualifications=frozenset({("w", "A"), ("w", "B")}),
    )
    loaded = SimpleNamespace(problem=problem, arrivals=((0.0, "r", "A"),))
    result = SimpleNamespace(status=SolveStatus.OPTIMAL, z=0.1)
    snapshot = experiments._configuration_reproducibility(loaded, result)
    assert snapshot["effective"]["global_load"] is None
    assert snapshot["effective"]["speed_ratio"] is None
    assert snapshot["ps_solution"]["probabilities"] is None
    assert snapshot["ps_solution"]["workloads"] is None
