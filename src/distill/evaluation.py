"""Accuracy, agreement, latency and throughput measurement utilities."""

from __future__ import annotations

import copy
import logging
import statistics
import time
from dataclasses import dataclass

import torch
from torch import nn

from distill.data import TokenizedClassificationDataset, make_dataloader
from distill.models import set_attention_implementation

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClassificationEvaluation:
    """Predictions and scalar classification metrics for a dataset."""

    accuracy: float
    labels: tuple[int, ...]
    predictions: tuple[int, ...]
    mean_loss: float


@dataclass(frozen=True)
class LatencyMeasurement:
    """Batch-one latency statistics in milliseconds."""

    median_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    repetitions: int
    sequence_length: int


@dataclass(frozen=True)
class ThroughputMeasurement:
    """Fixed-shape inference throughput statistics."""

    examples_per_second: float
    batches_per_second: float
    batch_size: int
    sequence_length: int
    repetitions: int
    device: str


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move every tensor in a batch to a device."""

    return {key: value.to(device, non_blocking=False) for key, value in batch.items()}


def synchronize_device(device: torch.device) -> None:
    """Synchronize CUDA or MPS devices when available."""

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def evaluate_classifier(
    model: nn.Module,
    dataset: TokenizedClassificationDataset,
    *,
    batch_size: int,
    pad_token_id: int,
    device: torch.device,
) -> ClassificationEvaluation:
    """Evaluate classification accuracy and mean cross-entropy loss."""

    was_training = model.training
    model.eval()
    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        pad_token_id=pad_token_id,
        shuffle=False,
        seed=0,
    )
    all_labels: list[int] = []
    all_predictions: list[int] = []
    loss_sum = 0.0
    example_count = 0
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            losses = torch.nn.functional.cross_entropy(logits, batch["labels"], reduction="sum")
            predictions = torch.argmax(logits, dim=-1)
            all_labels.extend(int(value) for value in batch["labels"].cpu().tolist())
            all_predictions.extend(int(value) for value in predictions.cpu().tolist())
            loss_sum += float(losses.detach().cpu().item())
            example_count += int(batch["labels"].numel())
    if example_count == 0:
        raise ValueError("cannot evaluate an empty dataset")
    correct = sum(int(pred == label) for pred, label in zip(all_predictions, all_labels, strict=True))
    if was_training:
        model.train()
    return ClassificationEvaluation(
        accuracy=correct / example_count,
        labels=tuple(all_labels),
        predictions=tuple(all_predictions),
        mean_loss=loss_sum / example_count,
    )


def prediction_agreement(
    reference_predictions: tuple[int, ...] | list[int],
    predictions: tuple[int, ...] | list[int],
) -> float:
    """Return the fraction of positions where two prediction vectors agree."""

    if len(reference_predictions) != len(predictions):
        raise ValueError("prediction vectors must have equal lengths")
    if not reference_predictions:
        raise ValueError("prediction vectors must be non-empty")
    matches = sum(int(a == b) for a, b in zip(reference_predictions, predictions, strict=True))
    return matches / len(predictions)


def fixed_length_input(
    dataset: TokenizedClassificationDataset,
    *,
    sequence_length: int,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Create one real validation example padded/truncated to a fixed length."""

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if len(dataset) == 0:
        raise ValueError("cannot build a latency input from an empty dataset")
    ids = list(dataset.examples[0].input_ids[:sequence_length])
    real_length = len(ids)
    ids.extend([pad_token_id] * (sequence_length - real_length))
    mask = [1] * real_length + [0] * (sequence_length - real_length)
    return {
        "input_ids": torch.tensor([ids], dtype=torch.long),
        "attention_mask": torch.tensor([mask], dtype=torch.long),
    }


def measure_cpu_latency(
    model: nn.Module,
    latency_input: dict[str, torch.Tensor],
    *,
    warmups: int,
    repetitions: int,
) -> LatencyMeasurement:
    """Measure median CPU batch-one latency in milliseconds.

    The model is deep-copied so the training copy remains on its original
    accelerator.  Every repetition uses the same fixed-shape real input, making
    the measurement comparable across architectures.
    """

    if warmups < 0 or repetitions <= 0:
        raise ValueError("warmups must be non-negative and repetitions positive")
    set_attention_implementation(model, "sdpa")
    cpu_model = copy.deepcopy(model).to(torch.device("cpu"))
    cpu_model.eval()
    cpu_input = {key: value.cpu() for key, value in latency_input.items()}
    with torch.inference_mode():
        for _ in range(warmups):
            cpu_model(**cpu_input)
        times_ms: list[float] = []
        for _ in range(repetitions):
            start = time.perf_counter()
            cpu_model(**cpu_input)
            times_ms.append((time.perf_counter() - start) * 1000.0)
    del cpu_model
    return LatencyMeasurement(
        median_ms=statistics.median(times_ms),
        mean_ms=statistics.fmean(times_ms),
        min_ms=min(times_ms),
        max_ms=max(times_ms),
        repetitions=repetitions,
        sequence_length=int(latency_input["input_ids"].shape[1]),
    )


def measure_accelerator_throughput(
    model: nn.Module,
    *,
    device: torch.device,
    vocab_size: int,
    batch_size: int,
    sequence_length: int,
    warmups: int,
    repetitions: int,
    seed: int,
) -> ThroughputMeasurement:
    """Measure fixed-shape inference throughput on CUDA/MPS (or CPU fallback)."""

    if batch_size <= 0 or sequence_length <= 0 or repetitions <= 0:
        raise ValueError("batch_size, sequence_length and repetitions must be positive")
    if vocab_size <= 1:
        raise ValueError("vocab_size must be greater than one")
    set_attention_implementation(model, "sdpa")
    model.eval()
    generator = torch.Generator()
    generator.manual_seed(seed)
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, sequence_length),
        generator=generator,
        dtype=torch.long,
    ).to(device)
    attention_mask = torch.ones_like(input_ids, device=device)
    with torch.inference_mode():
        for _ in range(warmups):
            model(input_ids=input_ids, attention_mask=attention_mask)
        synchronize_device(device)
        start = time.perf_counter()
        for _ in range(repetitions):
            model(input_ids=input_ids, attention_mask=attention_mask)
        synchronize_device(device)
        elapsed = time.perf_counter() - start
    if elapsed <= 0:
        raise RuntimeError("non-positive elapsed time while measuring throughput")
    batches_per_second = repetitions / elapsed
    return ThroughputMeasurement(
        examples_per_second=batches_per_second * batch_size,
        batches_per_second=batches_per_second,
        batch_size=batch_size,
        sequence_length=sequence_length,
        repetitions=repetitions,
        device=device.type,
    )
