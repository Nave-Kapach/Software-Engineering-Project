"""Exercise the same command used to present the demo."""

from collections import defaultdict
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys

import pytest


def test_demo_displays_valid_completions_and_measured_metrics(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-B", str(repo / "examples" / "demo_end_to_end.py")],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(repo / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    output = completed.stdout
    assert completed.stderr == ""
    assert list(tmp_path.iterdir()) == []
    assert "Synthetic example, not final experiment results" in output
    assert "Predicted peak utilization z: 0.500" in output
    assert re.search(r"^ +OP-1 +25\.0% +100\.0%$", output, re.MULTILINE)
    assert re.search(r"^ +OP-2 +75\.0% +0\.0%$", output, re.MULTILINE)

    inputs, results = output.split("4. Completed tasks by policy\n", 1)
    arrivals = {
        task_id: (task_type, float(arrival))
        for task_id, task_type, arrival in re.findall(
            r"^ +(T\d+) +(Review|Recovery) +(\d+\.\d+)$", inputs, re.MULTILINE
        )
    }
    assert set(arrivals) == {"T1", "T2", "T3", "T4", "T5", "T6"}
    horizon = max(arrival for _, arrival in arrivals.values())
    task_output, summary = results.split("5. Policy comparison", 1)
    policies = ("SIM-F(PS)", "GTW", "GWU")
    sections = re.split(r"^(SIM-F\(PS\)|GTW|GWU)$", task_output, flags=re.MULTILINE)
    assert tuple(sections[1::2]) == policies

    mean_waits = []
    for name, section in zip(policies, sections[2::2], strict=True):
        assert "PASS: 6/6 tasks completed; all assignments qualified." in section
        rows = [line.split() for line in section.splitlines() if re.match(r"^ +T\d+ ", line)]
        assert sorted(row[0] for row in rows) == sorted(arrivals)

        waits_by_type = defaultdict(list)
        busy_by_worker = defaultdict(float)
        for task_id, task_type, worker, *times in rows:
            arrival, start, end, wait = map(float, times)
            assert (task_type, arrival) == arrivals[task_id]
            assert worker in {"OP-1", "OP-2"}
            assert task_type == "Review" or worker == "OP-1"
            assert arrival <= start <= end
            assert wait == pytest.approx(start - arrival, abs=0.011)
            waits_by_type[task_type].append(wait)
            busy_by_worker[worker] += max(0, min(end, horizon) - start)

        summary_row = re.search(rf"^ +{re.escape(name)} +(.+)$", summary, re.MULTILINE)
        assert summary_row is not None
        fair_s, fair_t, mean_wait = map(float, summary_row.group(1).split())
        # The demo prints rounded timestamps, then computes metrics from full precision logs.
        assert fair_s == pytest.approx(max(busy_by_worker.values()) / horizon, abs=0.003)
        assert fair_t == pytest.approx(max(map(mean, waits_by_type.values())) * 0.20, abs=0.003)
        assert mean_wait == pytest.approx(mean(float(row[-1]) for row in rows), abs=0.006)
        mean_waits.append(mean_wait)

    assert max(mean_waits) > 0
