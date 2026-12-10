"""Metric-record construction helpers for experiment orchestration."""

from __future__ import annotations

import gc
from dataclasses import asdict
from typing import Any

import torch

from distill.config import ExperimentConfig, StudentSpec
from distill.data import SST2Data
from distill.evaluation import (
    evaluate_classifier,
    fixed_length_input,
    measure_accelerator_throughput,
    measure_cpu_latency,
    prediction_agreement,
)
from distill.models import count_parameters, count_trainable_parameters, serialized_state_dict_bytes
from distill.trainer import EpochRecord, StudentTrainingResult


def history_payload(epochs: tuple[EpochRecord, ...]) -> list[dict[str, Any]]:
    """Convert immutable epoch records into JSON-compatible dictionaries."""

    return [
        {
            "epoch": row.epoch,
            "train_loss": row.train_loss,
            "dev_accuracy": row.dev_accuracy,
            "mean_components": dict(row.mean_components),
        }
        for row in epochs
    ]


def configuration_payload(config: ExperimentConfig) -> dict[str, Any]:
    """Convert the frozen experiment configuration for JSON output."""

    payload = asdict(config)
    payload["students"] = [asdict(student) for student in config.students]
    return payload


def dataset_payload(data: SST2Data) -> dict[str, Any]:
    """Describe the exact dataset scale used in the run."""

    return {
        "dataset": "nyu-mll/glue/sst2",
        "tokenizer_name": data.tokenizer_name,
        "train_examples_used": len(data.train),
        "validation_examples_used": len(data.validation),
        "train_source_rows": data.train_source_rows,
        "validation_source_rows": data.validation_source_rows,
        "train_fraction": len(data.train) / data.train_source_rows,
        "validation_fraction": len(data.validation) / data.validation_source_rows,
    }


def benchmark_inference(
    model: torch.nn.Module,
    *,
    name: str,
    label: str,
    data: SST2Data,
    config: ExperimentConfig,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Measure parameter count, serialized size, CPU latency and accelerator throughput."""

    latency_input = fixed_length_input(
        data.validation,
        sequence_length=config.latency_input_length,
        pad_token_id=data.pad_token_id,
    )
    latency = measure_cpu_latency(
        model,
        latency_input,
        warmups=config.latency_warmups,
        repetitions=config.latency_reps,
    )
    throughput = measure_accelerator_throughput(
        model,
        device=device,
        vocab_size=data.vocab_size,
        batch_size=config.throughput_batch_size,
        sequence_length=config.throughput_input_length,
        warmups=config.throughput_warmups,
        repetitions=config.throughput_reps,
        seed=seed,
    )
    state_dict_bytes = serialized_state_dict_bytes(model)
    return {
        "name": name,
        "label": label,
        "parameters": count_parameters(model),
        "trainable_parameters": count_trainable_parameters(model),
        "serialized_state_dict_bytes": state_dict_bytes,
        "serialized_state_dict_mb": state_dict_bytes / (1024**2),
        "cpu_latency": asdict(latency),
        "accelerator_throughput": asdict(throughput),
    }


def evaluation_payload(
    model: torch.nn.Module,
    *,
    data: SST2Data,
    config: ExperimentConfig,
    device: torch.device,
    teacher_predictions: tuple[int, ...],
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Evaluate a model and measure prediction agreement with the teacher."""

    evaluation = evaluate_classifier(
        model,
        data.validation,
        batch_size=config.eval_batch_size,
        pad_token_id=data.pad_token_id,
        device=device,
    )
    agreement = prediction_agreement(teacher_predictions, evaluation.predictions)
    payload = {
        "accuracy": evaluation.accuracy,
        "mean_loss": evaluation.mean_loss,
        "teacher_agreement": agreement,
        "num_examples": len(evaluation.labels),
    }
    return payload, evaluation.predictions


def run_seed(config: ExperimentConfig, student_index: int) -> int:
    """Derive the deterministic seed shared by all methods for one student.

    Sharing the seed gives every method the same initial student weights and the
    same batch order, making method comparisons as controlled as possible in a
    single-seed study.
    """

    return config.seed + 101 * student_index


def student_run_record(
    result: StudentTrainingResult,
    *,
    spec: StudentSpec,
    method: str,
    seed: int,
    temperature: float,
    alpha: float,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    """Create the complete JSON-compatible record for one student run."""

    state_dict_bytes = serialized_state_dict_bytes(result.model)
    return {
        "student": spec.name,
        "student_label": spec.label,
        "architecture": asdict(spec),
        "method": method,
        "temperature": temperature,
        "alpha": alpha,
        "run_seed": seed,
        "parameters": count_parameters(result.model),
        "trainable_parameters": count_trainable_parameters(result.model),
        "projection_parameters": result.projection_parameters,
        "serialized_state_dict_bytes": state_dict_bytes,
        "serialized_state_dict_mb": state_dict_bytes / (1024**2),
        "evaluation": evaluation,
        "training_history": history_payload(result.epochs),
        "training_wall_time_seconds": result.wall_time_seconds,
        "best_epoch": result.best_epoch,
        "best_dev_accuracy_during_training": result.best_dev_accuracy,
    }


def release_accelerator_memory(device: torch.device) -> None:
    """Release unused accelerator memory after a model is no longer needed."""

    gc.collect()
    if device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
