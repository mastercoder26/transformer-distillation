"""Knowledge-distillation losses and layer-alignment utilities.

The math in this module is intentionally explicit because the unit tests check
it against hand-computed values on tiny tensors.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def validate_temperature(temperature: float) -> None:
    """Raise ``ValueError`` unless a distillation temperature is positive."""

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")


def temperature_scaled_softmax(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return softmax probabilities of ``logits / temperature``."""

    validate_temperature(temperature)
    return F.softmax(logits / temperature, dim=-1)


def logit_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Compute Hinton-style temperature-scaled KL distillation loss.

    The returned value is ``KL(teacher || student) * temperature**2`` with a
    batch mean.  The ``T^2`` factor compensates for the small gradients produced
    by high-temperature soft targets.
    """

    validate_temperature(temperature)
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "student and teacher logits must have identical shapes, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if student_logits.ndim != 2:
        raise ValueError(f"logits must be rank-2 [batch, classes], got shape {student_logits.shape}")
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature**2)


def map_student_layers(student_layers: int, teacher_layers: int) -> tuple[int, ...]:
    """Map student encoder layer numbers (1-based) onto teacher layer numbers.

    Layers are mapped proportionally through the encoder depth, excluding the
    embedding output at index zero.  For example, a two-layer student distilled
    from a four-layer teacher maps to teacher layers ``(2, 4)``; equal-depth
    models map one-to-one.
    """

    if student_layers <= 0 or teacher_layers <= 0:
        raise ValueError("student_layers and teacher_layers must both be positive")
    mapped: list[int] = []
    for student_index in range(student_layers):
        proportional = ((student_index + 1) * teacher_layers) / student_layers
        teacher_layer = int(round(proportional))
        mapped.append(min(teacher_layers, max(1, teacher_layer)))
    return tuple(mapped)


class HiddenStateProjector(nn.Module):
    """Per-layer learned linear projections from student to teacher width."""

    def __init__(self, num_layers: int, student_width: int, teacher_width: int) -> None:
        super().__init__()
        if num_layers <= 0 or student_width <= 0 or teacher_width <= 0:
            raise ValueError("num_layers, student_width and teacher_width must be positive")
        self.num_layers = num_layers
        self.student_width = student_width
        self.teacher_width = teacher_width
        self.projections = nn.ModuleList(
            nn.Linear(student_width, teacher_width) for _ in range(num_layers)
        )

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Project one hidden tensor per student encoder layer."""

        if len(hidden_states) != self.num_layers:
            raise ValueError(
                f"expected {self.num_layers} student hidden states, got {len(hidden_states)}"
            )
        return tuple(
            projection(hidden)
            for projection, hidden in zip(self.projections, hidden_states, strict=True)
        )


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=values.dtype)
    denominator = weights.sum().clamp_min(torch.finfo(values.dtype).eps)
    return (values * weights).sum() / denominator


def masked_token_mse(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error over real (non-padding) token hidden states."""

    if student_hidden.shape != teacher_hidden.shape:
        raise ValueError(
            "projected student and teacher hidden states must have identical shapes, got "
            f"{tuple(student_hidden.shape)} and {tuple(teacher_hidden.shape)}"
        )
    if student_hidden.ndim != 3:
        raise ValueError("hidden states must have shape [batch, sequence, width]")
    token_mse = (student_hidden - teacher_hidden).pow(2).mean(dim=-1)
    return _masked_mean(token_mse, attention_mask)


def hidden_state_loss(
    student_hidden_states: Sequence[torch.Tensor],
    teacher_hidden_states: Sequence[torch.Tensor],
    projector: HiddenStateProjector,
    attention_mask: torch.Tensor,
    layer_mapping: Sequence[int] | None = None,
) -> torch.Tensor:
    """Compute masked hidden-state MSE with learned student projections.

    ``student_hidden_states`` and ``teacher_hidden_states`` are the transformer
    output tuples including embeddings at index zero.  Only encoder layers
    (indices one and above) participate in the loss.
    """

    student_layer_count = len(student_hidden_states) - 1
    teacher_layer_count = len(teacher_hidden_states) - 1
    if student_layer_count <= 0 or teacher_layer_count <= 0:
        raise ValueError("hidden-state tuples must include embeddings plus at least one layer")
    mapping = tuple(layer_mapping or map_student_layers(student_layer_count, teacher_layer_count))
    if len(mapping) != student_layer_count:
        raise ValueError(f"layer mapping length {len(mapping)} != student layers {student_layer_count}")
    encoder_outputs = tuple(student_hidden_states[1:])
    projected = projector(encoder_outputs)
    losses = []
    for student_zero_index, teacher_layer in enumerate(mapping):
        if teacher_layer < 1 or teacher_layer > teacher_layer_count:
            raise ValueError(f"mapped teacher layer {teacher_layer} outside 1..{teacher_layer_count}")
        losses.append(
            masked_token_mse(
                projected[student_zero_index],
                teacher_hidden_states[teacher_layer],
                attention_mask,
            )
        )
    return torch.stack(losses).mean()


def masked_attention_mse(
    student_attention: torch.Tensor,
    teacher_attention: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE between head-averaged attention maps at valid query/key pairs."""

    if student_attention.ndim != 4 or teacher_attention.ndim != 4:
        raise ValueError("attention tensors must have shape [batch, heads, sequence, sequence]")
    if student_attention.shape[0] != teacher_attention.shape[0] or student_attention.shape[2:] != teacher_attention.shape[2:]:
        raise ValueError(
            "student and teacher attention tensors must agree in batch and sequence dimensions, got "
            f"{tuple(student_attention.shape)} and {tuple(teacher_attention.shape)}"
        )
    student_avg = student_attention.mean(dim=1)
    teacher_avg = teacher_attention.mean(dim=1)
    squared_error = (student_avg - teacher_avg).pow(2)
    valid_queries = attention_mask.to(dtype=torch.bool)[:, :, None]
    valid_keys = attention_mask.to(dtype=torch.bool)[:, None, :]
    valid_pairs = (valid_queries & valid_keys).to(dtype=squared_error.dtype)
    return _masked_mean(squared_error, valid_pairs)


def attention_transfer_loss(
    student_attentions: Sequence[torch.Tensor],
    teacher_attentions: Sequence[torch.Tensor],
    attention_mask: torch.Tensor,
    layer_mapping: Sequence[int] | None = None,
) -> torch.Tensor:
    """Compute masked, head-averaged attention-map MSE across mapped layers."""

    if len(student_attentions) == 0 or len(teacher_attentions) == 0:
        raise ValueError(
            "attention tuples are empty; use eager attention when output_attentions=True"
        )
    mapping = tuple(layer_mapping or map_student_layers(len(student_attentions), len(teacher_attentions)))
    if len(mapping) != len(student_attentions):
        raise ValueError(f"layer mapping length {len(mapping)} != student layers {len(student_attentions)}")
    losses = []
    for student_index, teacher_layer in enumerate(mapping):
        teacher_index = teacher_layer - 1
        if teacher_index < 0 or teacher_index >= len(teacher_attentions):
            raise ValueError(f"mapped teacher layer {teacher_layer} outside 1..{len(teacher_attentions)}")
        losses.append(
            masked_attention_mse(
                student_attentions[student_index],
                teacher_attentions[teacher_index],
                attention_mask,
            )
        )
    return torch.stack(losses).mean()


def combine_distillation_losses(
    *,
    method: str,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    labels: torch.Tensor,
    temperature: float,
    alpha: float,
    hidden_loss: torch.Tensor | None = None,
    attention_loss: torch.Tensor | None = None,
    hidden_weight: float = 0.1,
    attention_weight: float = 10.0,
) -> dict[str, torch.Tensor]:
    """Combine CE and method-specific distillation terms into a total loss."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    ce_loss = F.cross_entropy(student_logits, labels)
    zero = ce_loss.detach() * 0.0
    kd_loss = zero
    hidden_term = zero
    attention_term = zero

    if method == "ce":
        total = ce_loss
    elif method == "logit":
        if teacher_logits is None:
            raise ValueError("logit KD requires teacher logits")
        kd_loss = logit_kd_loss(student_logits, teacher_logits, temperature)
        total = (1.0 - alpha) * ce_loss + alpha * kd_loss
    elif method == "hidden":
        if hidden_loss is None:
            raise ValueError("hidden KD requires a hidden-state loss")
        hidden_term = hidden_loss
        total = ce_loss + hidden_weight * hidden_loss
    elif method == "attention":
        if attention_loss is None:
            raise ValueError("attention KD requires an attention loss")
        attention_term = attention_loss
        total = ce_loss + attention_weight * attention_loss
    elif method == "combined":
        if teacher_logits is None or hidden_loss is None or attention_loss is None:
            raise ValueError("combined KD requires logit, hidden and attention losses")
        kd_loss = logit_kd_loss(student_logits, teacher_logits, temperature)
        hidden_term = hidden_loss
        attention_term = attention_loss
        total = (
            (1.0 - alpha) * ce_loss
            + alpha * kd_loss
            + hidden_weight * hidden_loss
            + attention_weight * attention_loss
        )
    else:
        raise ValueError(f"unknown distillation method {method!r}")

    return {
        "total": total,
        "ce": ce_loss.detach(),
        "logit_kd": kd_loss.detach(),
        "hidden": hidden_term.detach(),
        "attention": attention_term.detach(),
    }
