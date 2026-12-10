"""Fast end-to-end smoke test of the real ``run_all --quick`` entry point."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_run_all_quick_end_to_end(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    artifacts = tmp_path / "results"
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "experiments" / "run_all.py"),
            "--quick",
            "--results-dir",
            str(artifacts),
            "--log-level",
            "WARNING",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=170,
        check=False,
    )
    assert completed.returncode == 0, (
        f"run_all --quick failed\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    metrics_path = artifacts / "metrics.json"
    chart_path = artifacts / "chart_data.json"
    dashboard_path = artifacts / "dashboard.png"
    assert metrics_path.exists()
    assert chart_path.exists()
    assert dashboard_path.exists()
    assert dashboard_path.stat().st_size > 10_000

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["mode"] == "quick"
    assert metrics["device"] in {"cpu", "mps", "cuda"}
    assert metrics["wall_time_seconds"] > 0
    assert len(metrics["student_runs"]) == 10  # 2 quick students x 5 methods
    assert len(metrics["temperature_alpha_sweep"]) == 4  # 2 temperatures x 2 alphas
    assert len(metrics["inference_benchmarks"]) == 3  # 2 students + teacher

    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    assert chart["project"] == "transformer-distillation"
    assert len(chart["panels"]) == 6
    assert [panel["title"][:3] for panel in chart["panels"]] == [
        "(a)",
        "(b)",
        "(c)",
        "(d)",
        "(e)",
        "(f)",
    ]
