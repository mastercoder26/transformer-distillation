"""End-to-end orchestration for the transformer-distillation study."""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from distill.charts import build_chart_data
from distill.config import METHODS, ExperimentConfig, full_config, quick_config
from distill.data import load_sst2
from distill.evaluation import evaluate_classifier
from distill.experiment_records import (
    benchmark_inference,
    configuration_payload,
    dataset_payload,
    evaluation_payload,
    history_payload,
    release_accelerator_memory,
    run_seed,
    student_run_record,
)
from distill.models import (
    build_student,
    build_teacher,
    count_parameters,
    count_trainable_parameters,
    serialized_state_dict_bytes,
)
from distill.trainer import train_student, train_teacher
from distill.util import detect_device, hardware_info, package_versions, seed_everything, utc_now_iso, write_json

LOGGER = logging.getLogger(__name__)


def config_for_mode(mode: str) -> ExperimentConfig:
    """Return the immutable configuration for a supported run mode."""

    if mode == "full":
        return full_config()
    if mode == "quick":
        return quick_config()
    raise ValueError(f"mode must be 'full' or 'quick', got {mode!r}")


def _render_dashboard(root: Path, results_dir: Path) -> None:
    """Render the committed dashboard with the verbatim shared renderer."""

    script = root / "scripts" / "render_dashboard.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input",
            str(results_dir / "chart_data.json"),
            "--output",
            str(results_dir / "dashboard.png"),
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "dashboard rendering failed with exit code "
            f"{completed.returncode}: {completed.stderr.strip()}"
        )
    if completed.stdout.strip():
        LOGGER.info("renderer: %s", completed.stdout.strip())


def _teacher_payload(
    teacher: torch.nn.Module,
    teacher_result_epochs: tuple[Any, ...],
    teacher_wall_time: float,
    best_epoch: int,
    best_dev_accuracy: float,
    evaluation: Any,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Create the complete teacher metrics record."""

    state_dict_bytes = serialized_state_dict_bytes(teacher)
    return {
        "name": config.teacher_name,
        "pretrained": config.teacher_pretrained,
        "architecture": {
            "num_layers": int(teacher.config.num_hidden_layers),
            "hidden_size": int(teacher.config.hidden_size),
            "num_attention_heads": int(teacher.config.num_attention_heads),
        },
        "parameters": count_parameters(teacher),
        "trainable_parameters": count_trainable_parameters(teacher),
        "serialized_state_dict_bytes": state_dict_bytes,
        "serialized_state_dict_mb": state_dict_bytes / (1024**2),
        "evaluation": {
            "accuracy": evaluation.accuracy,
            "mean_loss": evaluation.mean_loss,
            "teacher_agreement": 1.0,
            "num_examples": len(evaluation.labels),
        },
        "training_history": history_payload(teacher_result_epochs),
        "training_wall_time_seconds": teacher_wall_time,
        "best_epoch": best_epoch,
        "best_dev_accuracy_during_training": best_dev_accuracy,
    }


def run_experiment(
    *,
    root: Path,
    mode: str,
    device_override: str = "auto",
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all experiments, write result artifacts and render the dashboard."""

    started = time.perf_counter()
    config = config_for_mode(mode)
    device = detect_device(device_override)
    root = root.resolve()
    cache_dir = root / "data" / "raw" / "hf"
    results_dir = (results_dir or (root / "results")).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("starting %s mode on %s", mode, device.type)

    seed_everything(config.seed)
    data = load_sst2(
        cache_dir=cache_dir,
        tokenizer_name=config.tokenizer_name,
        train_examples=config.train_examples,
        eval_examples=config.eval_examples,
        max_length=config.max_length,
        seed=config.seed,
    )

    teacher = build_teacher(
        teacher_name=config.teacher_name,
        pretrained=config.teacher_pretrained,
        cache_dir=cache_dir,
        vocab_size=data.vocab_size,
    )
    teacher_result = train_teacher(
        teacher,
        train_dataset=data.train,
        validation_dataset=data.validation,
        config=config,
        pad_token_id=data.pad_token_id,
        device=device,
    )
    teacher = teacher_result.model
    teacher_evaluation = evaluate_classifier(
        teacher,
        data.validation,
        batch_size=config.eval_batch_size,
        pad_token_id=data.pad_token_id,
        device=device,
    )
    teacher_predictions = teacher_evaluation.predictions
    teacher_inference = benchmark_inference(
        teacher,
        name="teacher",
        label="teacher L4-H512",
        data=data,
        config=config,
        device=device,
        seed=config.seed + 5000,
    )
    teacher_metrics = _teacher_payload(
        teacher,
        teacher_result.epochs,
        teacher_result.wall_time_seconds,
        teacher_result.best_epoch,
        teacher_result.best_dev_accuracy,
        teacher_evaluation,
        config,
    )
    del teacher_result
    release_accelerator_memory(device)

    student_runs: list[dict[str, Any]] = []
    inference_by_student: dict[str, dict[str, Any]] = {}
    for student_index, spec in enumerate(config.students):
        for method in METHODS:
            seed = run_seed(config, student_index)
            seed_everything(seed)
            student = build_student(spec, vocab_size=data.vocab_size, pad_token_id=data.pad_token_id)
            LOGGER.info("training student=%s method=%s seed=%d", spec.name, method, seed)
            result = train_student(
                student,
                teacher=teacher,
                spec=spec,
                method=method,
                train_dataset=data.train,
                validation_dataset=data.validation,
                config=config,
                pad_token_id=data.pad_token_id,
                device=device,
                run_seed=seed,
            )
            evaluation, _student_predictions = evaluation_payload(
                result.model,
                data=data,
                config=config,
                device=device,
                teacher_predictions=teacher_predictions,
            )
            student_runs.append(
                student_run_record(
                    result,
                    spec=spec,
                    method=method,
                    seed=seed,
                    temperature=config.temperature if method in {"logit", "combined"} else 0.0,
                    alpha=config.alpha if method in {"logit", "combined"} else 0.0,
                    evaluation=evaluation,
                )
            )
            if method == "ce":
                inference_by_student[spec.name] = benchmark_inference(
                    result.model,
                    name=spec.name,
                    label=spec.label,
                    data=data,
                    config=config,
                    device=device,
                    seed=seed + 7000,
                )
            del student, result
            release_accelerator_memory(device)

    student_order = {spec.name: index for index, spec in enumerate(config.students)}
    inference_benchmarks = sorted(inference_by_student.values(), key=lambda row: student_order[row["name"]])
    inference_benchmarks.append(teacher_inference)

    sweep_records: list[dict[str, Any]] = []
    main_spec = next(spec for spec in config.students if spec.name == config.main_student)
    main_index = list(config.students).index(main_spec)
    main_logit = next(
        row for row in student_runs if row["student"] == config.main_student and row["method"] == "logit"
    )
    sweep_index = 0
    for alpha in config.sweep_alphas:
        for temperature in config.sweep_temperatures:
            sweep_index += 1
            if temperature == config.temperature and alpha == config.alpha:
                sweep_records.append(
                    {
                        "student": main_logit["student"],
                        "student_label": main_logit["student_label"],
                        "method": "logit",
                        "temperature": temperature,
                        "alpha": alpha,
                        "evaluation": dict(main_logit["evaluation"]),
                        "training_history": list(main_logit["training_history"]),
                        "training_wall_time_seconds": main_logit["training_wall_time_seconds"],
                        "reused_main_logit_run": True,
                        "run_seed": main_logit["run_seed"],
                        "best_epoch": main_logit["best_epoch"],
                        "best_dev_accuracy_during_training": main_logit["best_dev_accuracy_during_training"],
                    }
                )
                continue

            seed = run_seed(config, main_index)
            seed_everything(seed)
            student = build_student(main_spec, vocab_size=data.vocab_size, pad_token_id=data.pad_token_id)
            LOGGER.info(
                "sweep student=%s temperature=%s alpha=%s seed=%d",
                main_spec.name,
                temperature,
                alpha,
                seed,
            )
            result = train_student(
                student,
                teacher=teacher,
                spec=main_spec,
                method="logit",
                train_dataset=data.train,
                validation_dataset=data.validation,
                config=config,
                pad_token_id=data.pad_token_id,
                device=device,
                run_seed=seed,
                temperature=temperature,
                alpha=alpha,
            )
            evaluation, _ = evaluation_payload(
                result.model,
                data=data,
                config=config,
                device=device,
                teacher_predictions=teacher_predictions,
            )
            sweep_records.append(
                {
                    "student": main_spec.name,
                    "student_label": main_spec.label,
                    "method": "logit",
                    "temperature": temperature,
                    "alpha": alpha,
                    "evaluation": evaluation,
                    "training_history": history_payload(result.epochs),
                    "training_wall_time_seconds": result.wall_time_seconds,
                    "reused_main_logit_run": False,
                    "run_seed": seed,
                    "best_epoch": result.best_epoch,
                    "best_dev_accuracy_during_training": result.best_dev_accuracy,
                }
            )
            del student, result
            release_accelerator_memory(device)

    metrics: dict[str, Any] = {
        "project": "transformer-distillation",
        "title": "Transformer Knowledge Distillation",
        "generated_at": utc_now_iso(),
        "mode": mode,
        "seed": config.seed,
        "device": device.type,
        "hardware": hardware_info(device),
        "versions": package_versions(),
        "configuration": configuration_payload(config),
        "dataset": dataset_payload(data),
        "teacher": teacher_metrics,
        "student_runs": student_runs,
        "temperature_alpha_sweep": sweep_records,
        "inference_benchmarks": inference_benchmarks,
        "wall_time_seconds": None,
    }

    chart_data = build_chart_data(metrics)
    write_json(results_dir / "chart_data.json", chart_data)
    _render_dashboard(root, results_dir)
    metrics["wall_time_seconds"] = time.perf_counter() - started
    write_json(results_dir / "metrics.json", metrics)
    LOGGER.info("completed %s mode in %.1f seconds", mode, metrics["wall_time_seconds"])
    return metrics
