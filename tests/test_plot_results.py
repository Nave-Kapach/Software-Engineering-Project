import csv
from pathlib import Path
import runpy

import pytest


def test_missing_duration_omits_window_from_axis_and_caption(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    root = Path(__file__).resolve().parents[1]
    plots = runpy.run_path(str(root / "scripts" / "plot_results.py"))
    summary = tmp_path / "summary.csv"
    with (root / plots["DEFAULT_SUMMARY_CSV"]).open(encoding="utf-8") as src:
        reader = csv.DictReader(src)
        fields = [name for name in reader.fieldnames if name != "measurement_duration"]
        with summary.open("w", encoding="utf-8", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(reader)

    groups = []

    def inspect_figure(fig, path):
        assert fig.axes[0].get_ylabel() == "FAIR-S: Max Operator Utilization (fraction)"
        caption = fig.texts[-1].get_text()
        assert "sample standard deviations" in caption
        assert "window" not in caption and "H=" not in caption
        groups.append(path.stem)

    monkeypatch.setattr(plots["plt"].Figure, "savefig", inspect_figure)
    plots["generate_plots"](summary, tmp_path / "plots")
    assert groups == ["1_system_load", "2_skill_overlap", "3_speed_heterogeneity"]
