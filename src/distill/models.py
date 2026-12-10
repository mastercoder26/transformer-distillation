"""Model construction and architecture metadata utilities."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, BertConfig, BertForSequenceClassification

from distill.config import StudentSpec

LOGGER = logging.getLogger(__name__)


def build_teacher(
    *,
    teacher_name: str,
    pretrained: bool,
    cache_dir: Path,
    vocab_size: int,
) -> BertForSequenceClassification:
    """Build the teacher, either pretrained or as a tiny random smoke-test model."""

    if pretrained:
        LOGGER.info("loading pretrained teacher %s", teacher_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            teacher_name,
            num_labels=2,
            cache_dir=str(cache_dir / "models"),
        )
    else:
        LOGGER.info("building randomly initialized quick-mode teacher")
        config = BertConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=1024,
            num_labels=2,
            max_position_embeddings=128,
        )
        model = BertForSequenceClassification(config)
    if not isinstance(model, BertForSequenceClassification):
        raise TypeError(f"expected a BERT classifier, got {type(model).__name__}")
    return model


def build_student(
    spec: StudentSpec,
    *,
    vocab_size: int,
    pad_token_id: int,
) -> BertForSequenceClassification:
    """Build a randomly initialized BERT student from an architecture spec."""

    if spec.hidden_size % spec.num_attention_heads != 0:
        raise ValueError(
            f"hidden size {spec.hidden_size} is not divisible by {spec.num_attention_heads} heads"
        )
    config = BertConfig(
        vocab_size=vocab_size,
        hidden_size=spec.hidden_size,
        num_hidden_layers=spec.num_layers,
        num_attention_heads=spec.num_attention_heads,
        intermediate_size=spec.intermediate_size,
        num_labels=2,
        max_position_embeddings=128,
        pad_token_id=pad_token_id,
    )
    return BertForSequenceClassification(config)


def set_attention_implementation(model: nn.Module, implementation: str) -> None:
    """Set eager/SDPA attention when supported by the installed transformers."""

    setter = getattr(model, "set_attn_implementation", None)
    if callable(setter):
        setter(implementation)
    else:
        LOGGER.debug("model %s does not expose set_attn_implementation", type(model).__name__)


def count_parameters(model: nn.Module) -> int:
    """Count all parameters in a model."""

    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def serialized_state_dict_bytes(model: nn.Module) -> int:
    """Return the byte size of the model's serialized state dict."""

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return len(buffer.getvalue())


def projection_parameter_count(projector: nn.Module | None) -> int:
    """Return the number of auxiliary projection parameters, if present."""

    if projector is None:
        return 0
    return count_parameters(projector)
