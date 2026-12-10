"""Training loops for teacher fine-tuning and student distillation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from distill.config import ExperimentConfig, StudentSpec
from distill.data import TokenizedClassificationDataset, make_dataloader
from distill.evaluation import evaluate_classifier, move_batch_to_device
from distill.losses import (
    HiddenStateProjector,
    attention_transfer_loss,
    combine_distillation_losses,
    hidden_state_loss,
    map_student_layers,
)
from distill.models import projection_parameter_count, set_attention_implementation

LOGGER = logging.getLogger(__name__)

LOSS_KEYS: tuple[str, ...] = ("total", "ce", "logit_kd", "hidden", "attention")


@dataclass(frozen=True)
class EpochRecord:
    """Metrics recorded after one training epoch."""

    epoch: int
    train_loss: float
    dev_accuracy: float
    mean_components: dict[str, float]


@dataclass(frozen=True)
class TeacherTrainingResult:
    """A fine-tuned teacher and its convergence history."""

    model: nn.Module
    epochs: tuple[EpochRecord, ...]
    wall_time_seconds: float
    best_epoch: int
    best_dev_accuracy: float


@dataclass(frozen=True)
class StudentTrainingResult:
    """A distilled student and its convergence history."""

    model: nn.Module
    epochs: tuple[EpochRecord, ...]
    wall_time_seconds: float
    projection_parameters: int
    best_epoch: int
    best_dev_accuracy: float


def _clone_state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return an independent CPU copy of a model state dict."""

    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _optimizer_groups(parameters: Iterable[nn.Parameter], weight_decay: float) -> list[dict[str, object]]:
    """Create AdamW parameter groups with weight decay only on matrix-like tensors."""

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for parameter in parameters:
        if not parameter.requires_grad:
            continue
        if parameter.ndim >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _make_optimizer(
    parameters: Iterable[nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    total_steps: int,
    warmup_ratio: float,
) -> tuple[AdamW, LambdaLR]:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    optimizer = AdamW(_optimizer_groups(parameters, weight_decay), lr=lr)
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step: int) -> float:
        current = step + 1
        if current <= warmup_steps:
            return current / warmup_steps
        remaining = max(1, total_steps - warmup_steps)
        return max(0.0, (total_steps - current) / remaining)

    return optimizer, LambdaLR(optimizer, lr_lambda)


def _zero_component_totals() -> dict[str, float]:
    return {key: 0.0 for key in LOSS_KEYS}


def _mean_components(totals: dict[str, float], steps: int) -> dict[str, float]:
    if steps <= 0:
        raise ValueError("cannot average over zero steps")
    return {key: totals[key] / steps for key in LOSS_KEYS}


def train_teacher(
    teacher: nn.Module,
    *,
    train_dataset: TokenizedClassificationDataset,
    validation_dataset: TokenizedClassificationDataset,
    config: ExperimentConfig,
    pad_token_id: int,
    device: torch.device,
) -> TeacherTrainingResult:
    """Fine-tune the teacher with ordinary cross-entropy supervision."""

    start = time.perf_counter()
    teacher.to(device)
    teacher.train()
    set_attention_implementation(teacher, "sdpa")
    loader = make_dataloader(
        train_dataset,
        batch_size=config.batch_size,
        pad_token_id=pad_token_id,
        shuffle=True,
        seed=config.seed,
        length_grouped=True,
    )
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * config.teacher_epochs
    optimizer, scheduler = _make_optimizer(
        teacher.parameters(),
        lr=config.teacher_lr,
        weight_decay=config.weight_decay,
        total_steps=total_steps,
        warmup_ratio=config.warmup_ratio,
    )
    epochs: list[EpochRecord] = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, config.teacher_epochs + 1):
        totals = _zero_component_totals()
        steps = 0
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = teacher(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), config.gradient_clip)
            optimizer.step()
            scheduler.step()
            totals["total"] += float(loss.detach().cpu().item())
            totals["ce"] += float(loss.detach().cpu().item())
            steps += 1
        evaluation = evaluate_classifier(
            teacher,
            validation_dataset,
            batch_size=config.eval_batch_size,
            pad_token_id=pad_token_id,
            device=device,
        )
        if evaluation.accuracy > best_accuracy:
            best_accuracy = evaluation.accuracy
            best_epoch = epoch
            best_state = _clone_state_dict_to_cpu(teacher)
        components = _mean_components(totals, steps)
        epochs.append(
            EpochRecord(
                epoch=epoch,
                train_loss=components["total"],
                dev_accuracy=evaluation.accuracy,
                mean_components=components,
            )
        )
        LOGGER.info(
            "teacher epoch %d/%d loss=%.4f dev_acc=%.4f",
            epoch,
            config.teacher_epochs,
            components["total"],
            evaluation.accuracy,
        )
        teacher.train()
    if best_state is not None:
        teacher.load_state_dict(best_state)
        LOGGER.info("teacher restored best epoch %d dev_acc=%.4f", best_epoch, best_accuracy)
    teacher.eval()
    return TeacherTrainingResult(
        model=teacher,
        epochs=tuple(epochs),
        wall_time_seconds=time.perf_counter() - start,
        best_epoch=best_epoch,
        best_dev_accuracy=best_accuracy,
    )


def _method_needs_hidden(method: str) -> bool:
    return method in {"hidden", "combined"}


def _method_needs_attention(method: str) -> bool:
    return method in {"attention", "combined"}


def _method_needs_teacher(method: str) -> bool:
    return method != "ce"


def train_student(
    student: nn.Module,
    *,
    teacher: nn.Module,
    spec: StudentSpec,
    method: str,
    train_dataset: TokenizedClassificationDataset,
    validation_dataset: TokenizedClassificationDataset,
    config: ExperimentConfig,
    pad_token_id: int,
    device: torch.device,
    run_seed: int,
    temperature: float | None = None,
    alpha: float | None = None,
) -> StudentTrainingResult:
    """Train one student with one distillation method."""

    if method not in {"ce", "logit", "hidden", "attention", "combined"}:
        raise ValueError(f"unknown method {method!r}")
    start = time.perf_counter()
    active_temperature = config.temperature if temperature is None else temperature
    active_alpha = config.alpha if alpha is None else alpha
    needs_hidden = _method_needs_hidden(method)
    needs_attention = _method_needs_attention(method)
    needs_teacher = _method_needs_teacher(method)

    student.to(device)
    student.train()
    teacher.eval()
    attention_impl = "eager" if needs_attention else "sdpa"
    set_attention_implementation(student, attention_impl)
    set_attention_implementation(teacher, attention_impl)

    teacher_layers = int(getattr(teacher.config, "num_hidden_layers"))
    layer_mapping = map_student_layers(spec.num_layers, teacher_layers)
    projector: HiddenStateProjector | None = None
    if needs_hidden:
        teacher_width = int(getattr(teacher.config, "hidden_size"))
        projector = HiddenStateProjector(spec.num_layers, spec.hidden_size, teacher_width).to(device)

    parameters = list(student.parameters())
    if projector is not None:
        parameters.extend(projector.parameters())
    loader = make_dataloader(
        train_dataset,
        batch_size=config.batch_size,
        pad_token_id=pad_token_id,
        shuffle=True,
        seed=run_seed,
        length_grouped=True,
    )
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * config.student_epochs
    optimizer, scheduler = _make_optimizer(
        parameters,
        lr=config.student_lr,
        weight_decay=config.weight_decay,
        total_steps=total_steps,
        warmup_ratio=config.warmup_ratio,
    )
    torch.manual_seed(run_seed)  # keep dropout noise matched across methods

    epochs: list[EpochRecord] = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, config.student_epochs + 1):
        totals = _zero_component_totals()
        steps = 0
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            student_output = student(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_hidden_states=needs_hidden,
                output_attentions=needs_attention,
            )

            teacher_logits = None
            hidden_loss = None
            attention_loss = None
            if needs_teacher:
                with torch.no_grad():
                    teacher_output = teacher(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        output_hidden_states=needs_hidden,
                        output_attentions=needs_attention,
                    )
                teacher_logits = teacher_output.logits
                if needs_hidden:
                    if teacher_output.hidden_states is None or student_output.hidden_states is None:
                        raise RuntimeError("hidden-state outputs were requested but not returned")
                    hidden_loss = hidden_state_loss(
                        student_output.hidden_states,
                        teacher_output.hidden_states,
                        projector=projector,
                        attention_mask=batch["attention_mask"],
                        layer_mapping=layer_mapping,
                    )
                if needs_attention:
                    if teacher_output.attentions is None or student_output.attentions is None:
                        raise RuntimeError("attention outputs were requested but not returned")
                    attention_loss = attention_transfer_loss(
                        student_output.attentions,
                        teacher_output.attentions,
                        attention_mask=batch["attention_mask"],
                        layer_mapping=layer_mapping,
                    )

            losses = combine_distillation_losses(
                method=method,
                student_logits=student_output.logits,
                teacher_logits=teacher_logits,
                labels=batch["labels"],
                temperature=active_temperature,
                alpha=active_alpha,
                hidden_loss=hidden_loss,
                attention_loss=attention_loss,
                hidden_weight=config.hidden_weight,
                attention_weight=config.attention_weight,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(parameters, config.gradient_clip)
            optimizer.step()
            scheduler.step()
            for key in LOSS_KEYS:
                totals[key] += float(losses[key].detach().cpu().item())
            steps += 1

        evaluation = evaluate_classifier(
            student,
            validation_dataset,
            batch_size=config.eval_batch_size,
            pad_token_id=pad_token_id,
            device=device,
        )
        if evaluation.accuracy > best_accuracy:
            best_accuracy = evaluation.accuracy
            best_epoch = epoch
            best_state = _clone_state_dict_to_cpu(student)
        components = _mean_components(totals, steps)
        epochs.append(
            EpochRecord(
                epoch=epoch,
                train_loss=components["total"],
                dev_accuracy=evaluation.accuracy,
                mean_components=components,
            )
        )
        LOGGER.info(
            "%s/%s epoch %d/%d loss=%.4f dev_acc=%.4f",
            spec.name,
            method,
            epoch,
            config.student_epochs,
            components["total"],
            evaluation.accuracy,
        )
        student.train()

    if best_state is not None:
        student.load_state_dict(best_state)
    student.eval()
    return StudentTrainingResult(
        model=student,
        epochs=tuple(epochs),
        wall_time_seconds=time.perf_counter() - start,
        projection_parameters=projection_parameter_count(projector),
        best_epoch=best_epoch,
        best_dev_accuracy=best_accuracy,
    )
