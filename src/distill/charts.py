"""Build the six-panel chart contract from measured experiment metrics."""

from __future__ import annotations

import math
from typing import Any

from distill.config import METHODS, METHOD_LABELS
from distill.util import utc_now_iso

METHOD_COLORS: dict[str, str] = {
    "ce": "#6C757D",
    "logit": "#33658A",
    "hidden": "#2A9D8F",
    "attention": "#E09F3E",
    "combined": "#C83E4D",
}
TEACHER_COLOR = "#5E548E"


def round_significant(value: float | int, significant: int = 4) -> float | int:
    """Round a finite number to the requested significant digits."""

    if isinstance(value, int):
        return value
    if value == 0 or not math.isfinite(value):
        return 0.0 if value == 0 else value
    digits = significant - int(math.floor(math.log10(abs(value)))) - 1
    return round(value, digits)


def _pct(fraction: float) -> float:
    return float(round_significant(fraction * 100.0))


def _num(value: float) -> float | int:
    return round_significant(value)


def _run_lookup(metrics: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(run["student"], run["method"]): run for run in metrics["student_runs"]}


def _pareto_flags(entries: list[dict[str, Any]]) -> list[bool]:
    """Mark accuracy-maximizing points as parameters increase."""

    order = sorted(range(len(entries)), key=lambda i: (entries[i]["parameters"], -entries[i]["accuracy"]))
    best_accuracy = -1.0
    pareto_indices: set[int] = set()
    for index in order:
        accuracy = entries[index]["accuracy"]
        if accuracy > best_accuracy:
            pareto_indices.add(index)
            best_accuracy = accuracy
    return [index in pareto_indices for index in range(len(entries))]


def _panel_a(metrics: dict[str, Any]) -> dict[str, Any]:
    lookup = _run_lookup(metrics)
    main = metrics["configuration"]["main_student"]
    teacher_accuracy = metrics["teacher"]["evaluation"]["accuracy"]
    groups = [METHOD_LABELS[method] for method in METHODS]
    student_values = [_pct(lookup[(main, method)]["evaluation"]["accuracy"]) for method in METHODS]
    teacher_values = [_pct(teacher_accuracy) for _ in METHODS]
    return {
        "kind": "bar",
        "title": "(a) Dev accuracy by distillation method",
        "x_label": f"Method ({main} student)",
        "y_label": "SST-2 dev accuracy (%)",
        "groups": groups,
        "series": [
            {"name": "student", "values": student_values, "color": METHOD_COLORS["logit"]},
            {"name": "teacher reference", "values": teacher_values, "color": TEACHER_COLOR},
        ],
    }


def _panel_b(metrics: dict[str, Any]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for run in metrics["student_runs"]:
        entries.append(
            {
                "parameters": run["parameters"],
                "accuracy": run["evaluation"]["accuracy"],
                "label": f"{run['student_label']} {METHOD_LABELS[run['method']].replace(' KD', '')}",
                "method": run["method"],
                "student": run["student"],
            }
        )
    pareto = _pareto_flags(entries)
    best_by_student: dict[str, int] = {}
    for index, entry in enumerate(entries):
        previous = best_by_student.get(entry["student"])
        if previous is None or entry["accuracy"] > entries[previous]["accuracy"]:
            best_by_student[entry["student"]] = index
    best_indices = set(best_by_student.values())
    points: list[dict[str, Any]] = []
    for index, (entry, is_pareto) in enumerate(zip(entries, pareto, strict=True)):
        is_best_for_size = index in best_indices
        points.append(
            {
                "x": int(entry["parameters"]),
                "y": _pct(entry["accuracy"]),
                "label": entry["label"] if is_pareto or is_best_for_size else "",
                "size": 62 if is_pareto else 46 if is_best_for_size else 32,
                "color": METHOD_COLORS[entry["method"]],
            }
        )
    teacher = metrics["teacher"]
    points.append(
        {
            "x": int(teacher["parameters"]),
            "y": _pct(teacher["evaluation"]["accuracy"]),
            "label": "teacher",
            "size": 84,
            "color": TEACHER_COLOR,
        }
    )
    return {
        "kind": "scatter",
        "title": "(b) Accuracy versus parameter count",
        "x_label": "Parameters (log scale)",
        "y_label": "SST-2 dev accuracy (%)",
        "x_scale": "log",
        "points": points,
        "connect_in_x_order": False,
    }


def _panel_c(metrics: dict[str, Any]) -> dict[str, Any]:
    lookup = _run_lookup(metrics)
    main = metrics["configuration"]["main_student"]
    series: list[dict[str, Any]] = []
    for method in METHODS:
        history = lookup[(main, method)]["training_history"]
        series.append(
            {
                "name": METHOD_LABELS[method],
                "x": [int(row["epoch"]) for row in history],
                "y": [_pct(row["dev_accuracy"]) for row in history],
                "color": METHOD_COLORS[method],
            }
        )
    epochs = series[0]["x"] if series else [1]
    teacher_accuracy = _pct(metrics["teacher"]["evaluation"]["accuracy"])
    series.append(
        {
            "name": "teacher",
            "x": epochs,
            "y": [teacher_accuracy for _ in epochs],
            "color": TEACHER_COLOR,
            "dashed": True,
        }
    )
    return {
        "kind": "line",
        "title": "(c) Dev accuracy convergence",
        "x_label": "Epoch",
        "y_label": "SST-2 dev accuracy (%)",
        "series": series,
    }


def _panel_d(metrics: dict[str, Any]) -> dict[str, Any]:
    sweep = metrics["temperature_alpha_sweep"]
    temperatures = sorted({float(row["temperature"]) for row in sweep})
    alphas = sorted({float(row["alpha"]) for row in sweep})
    lookup = {(float(row["temperature"]), float(row["alpha"])): row for row in sweep}
    matrix = []
    for alpha in alphas:
        matrix.append(
            [_pct(lookup[(temperature, alpha)]["evaluation"]["accuracy"]) for temperature in temperatures]
        )
    return {
        "kind": "heatmap",
        "title": "(d) Logit-KD temperature × alpha sweep",
        "x_label": "Temperature",
        "y_label": "Distillation weight α",
        "x_labels": [str(int(t)) if t.is_integer() else str(t) for t in temperatures],
        "y_labels": [str(a) for a in alphas],
        "matrix": matrix,
        "value_format": ".1f",
    }


def _panel_e(metrics: dict[str, Any]) -> dict[str, Any]:
    benchmarks = metrics["inference_benchmarks"]
    groups = [row["label"] for row in benchmarks]
    return {
        "kind": "twin",
        "title": "(e) Batch-1 latency and accelerator throughput",
        "x_label": "Model",
        "y_label": "CPU latency, batch 1 (ms)",
        "y2_label": "Throughput (examples/s)",
        "groups": groups,
        "bars": {
            "name": "CPU latency",
            "values": [_num(row["cpu_latency"]["median_ms"]) for row in benchmarks],
            "color": "#33658A",
        },
        "line": {
            "name": "accelerator throughput",
            "values": [_num(row["accelerator_throughput"]["examples_per_second"]) for row in benchmarks],
            "color": "#C83E4D",
        },
    }


def _panel_f(metrics: dict[str, Any]) -> dict[str, Any]:
    lookup = _run_lookup(metrics)
    teacher_accuracy = metrics["teacher"]["evaluation"]["accuracy"]
    series: list[dict[str, Any]] = []
    students = metrics["configuration"]["students"]
    for method in ("logit", "hidden", "attention", "combined"):
        x_values: list[int] = []
        y_values: list[float] = []
        for student in students:
            name = student["name"]
            ce_accuracy = lookup[(name, "ce")]["evaluation"]["accuracy"]
            method_accuracy = lookup[(name, method)]["evaluation"]["accuracy"]
            denominator = teacher_accuracy - ce_accuracy
            if abs(denominator) < 1e-12:
                continue
            gap_closed = (method_accuracy - ce_accuracy) / denominator * 100.0
            if math.isfinite(gap_closed):
                x_values.append(int(lookup[(name, method)]["parameters"]))
                y_values.append(float(round_significant(gap_closed)))
        series.append(
            {
                "name": METHOD_LABELS[method],
                "x": x_values,
                "y": y_values,
                "color": METHOD_COLORS[method],
            }
        )
    return {
        "kind": "line",
        "title": "(f) Teacher–baseline accuracy gap closed",
        "x_label": "Student parameters (log scale)",
        "y_label": "Gap closed vs CE baseline (%)",
        "x_scale": "log",
        "series": series,
    }


def build_chart_data(metrics: dict[str, Any]) -> dict[str, Any]:
    """Build the exact six-panel chart-data object required by the contract."""

    return {
        "project": "transformer-distillation",
        "title": "Transformer Knowledge Distillation",
        "generated_at": utc_now_iso(),
        "panels": [
            _panel_a(metrics),
            _panel_b(metrics),
            _panel_c(metrics),
            _panel_d(metrics),
            _panel_e(metrics),
            _panel_f(metrics),
        ],
    }
