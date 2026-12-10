"""Tests for student construction and parameter accounting."""

from __future__ import annotations

import torch

from distill.config import FULL_STUDENTS
from distill.models import build_student, count_parameters, serialized_state_dict_bytes, set_attention_implementation


def test_student_construction_uses_requested_architecture() -> None:
    spec = FULL_STUDENTS[0]
    torch.manual_seed(0)
    model = build_student(spec, vocab_size=1000, pad_token_id=0)
    assert model.config.num_hidden_layers == spec.num_layers
    assert model.config.hidden_size == spec.hidden_size
    assert model.config.num_attention_heads == spec.num_attention_heads
    assert model.config.intermediate_size == spec.hidden_size * 4
    assert model.config.num_labels == 2


def test_student_rejects_indivisible_attention_heads() -> None:
    bad_spec = type(FULL_STUDENTS[0])(
        name="bad", num_layers=1, hidden_size=130, num_attention_heads=4
    )
    try:
        build_student(bad_spec, vocab_size=1000, pad_token_id=0)
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("invalid architecture should raise ValueError")


def test_serialized_state_dict_size_is_positive_and_stable() -> None:
    torch.manual_seed(0)
    model = build_student(FULL_STUDENTS[0], vocab_size=1000, pad_token_id=0)
    first = serialized_state_dict_bytes(model)
    second = serialized_state_dict_bytes(model)
    assert first == second
    assert first > 0
    assert count_parameters(model) > 0


def test_eager_attention_returns_nonempty_attention_tuple() -> None:
    torch.manual_seed(0)
    model = build_student(FULL_STUDENTS[0], vocab_size=1000, pad_token_id=0)
    set_attention_implementation(model, "eager")
    output = model(
        input_ids=torch.randint(0, 1000, (2, 6)),
        attention_mask=torch.ones(2, 6, dtype=torch.long),
        output_attentions=True,
    )
    assert output.attentions is not None
    assert len(output.attentions) == FULL_STUDENTS[0].num_layers
    assert output.attentions[0].shape[-2:] == (6, 6)
