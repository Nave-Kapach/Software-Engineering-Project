from pathlib import Path
import pytest

from fairtask import SolveStatus, solve_ps
from fairtask.data_loaders import load_nyc311_dataset


def _write_sample_csv(path: Path) -> Path:
    rows = [
        "unique_key,created_date,closed_date,complaint_type",
        "101,2025-10-01T08:00:00.000,2025-10-01T08:15:00.000,Noise - Residential",
        "102,2025-10-01T08:10:00.000,2025-10-01T08:40:00.000,Illegal Parking",
        "103,2025-10-01T08:20:00.000,2025-10-01T08:50:00.000,Noise - Residential",
        "104,2025-10-01T08:30:00.000,2025-10-01T09:00:00.000,Blocked Driveway",
        "105,2025-10-01T09:00:00.000,2025-10-01T09:20:00.000,Illegal Parking",
    ]
    csv_file = path / "mini_311.csv"
    csv_file.write_text("\n".join(rows), encoding="utf-8")
    return csv_file


def test_load_nyc311_produces_solvable_problem(tmp_path: Path):
    csv_file = _write_sample_csv(tmp_path)
    loaded = load_nyc311_dataset(
        csv_file,
        top_k_types=3,
        num_workers=3,
        target_load=0.70,
        skill_overlap=0.7,
        speed_heterogeneity=1.5,
    )
    assert len(loaded.arrivals) == 5
    assert loaded.arrivals[0][0] == 0.0
    assert loaded.arrivals[-1][0] == pytest.approx(1.0)
    assert set(loaded.problem.task_types) == {
        "Noise - Residential",
        "Illegal Parking",
        "Blocked Driveway",
    }

    ps_result = solve_ps(loaded.problem)
    assert ps_result.status is SolveStatus.OPTIMAL
    assert ps_result.strictly_stable is True


def test_missing_columns_raises_value_error(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("id,timestamp\n1,2025-10-01T08:00:00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="created_date"):
        load_nyc311_dataset(bad_csv)