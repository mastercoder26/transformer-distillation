"""Unit tests for distillation mathematics on tiny hand-computed tensors."""

from __future__ import annotations

import pytest
import torch

from distill.losses import (
    HiddenStateProjector,
    attention_transfer_loss,
    hidden_state_loss,
    logit_kd_loss,
    map_student_layers,
    masked_attention_mse,
    masked_token_mse,
    temperature_scaled_softmax,
)


def test_temperature_scaled_softmax_matches_hand_computed_values() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    probabilities = temperature_scaled_softmax(logits, temperature=2.0)
    expected = torch.tensor([[0.1863237232, 0.3071958857, 0.5064803911]])
    torch.testing.assert_close(probabilities, expected, rtol=1e-6, atol=1e-7)


def test_temperature_softmax_is_softer_than_unscaled_softmax() -> None:
    logits = torch.tensor([[0.0, 2.0]])
    plain = temperature_scaled_softmax(logits, temperature=1.0)
    soft = temperature_scaled_softmax(logits, temperature=4.0)
    assert soft[0, 0] > plain[0, 0]
    assert soft[0, 1] < plain[0, 1]
    torch.testing.assert_close(soft.sum(dim=-1), torch.tensor([1.0]))


def test_logit_kd_loss_matches_hand_computed_value() -> None:
    student_logits = torch.tensor([[1.0, 2.0]])
    teacher_logits = torch.tensor([[2.0, 1.0]])
    loss = logit_kd_loss(student_logits, teacher_logits, temperature=2.0)
    # At T=2: p_teacher=(0.622459352, 0.377540678),
    # log p_student=(-0.974076986, -0.474076986).  The KL times T^2 is:
    expected = torch.tensor(0.4898373485)
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-7)


def test_logit_kd_loss_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="positive"):
        logit_kd_loss(torch.zeros(1, 2), torch.zeros(1, 2), temperature=0.0)
    with pytest.raises(ValueError, match="identical shapes"):
        logit_kd_loss(torch.zeros(1, 2), torch.zeros(2, 2), temperature=1.0)


def test_map_student_layers_exact_examples() -> None:
    assert map_student_layers(2, 4) == (2, 4)
    assert map_student_layers(4, 4) == (1, 2, 3, 4)
    assert map_student_layers(3, 4) == (1, 3, 4)
    assert map_student_layers(1, 4) == (4,)


def test_map_student_layers_rejects_nonpositive_inputs() -> None:
    with pytest.raises(ValueError):
        map_student_layers(0, 4)
    with pytest.raises(ValueError):
        map_student_layers(2, 0)


def test_hidden_projection_shapes_are_per_layer() -> None:
    torch.manual_seed(0)
    projector = HiddenStateProjector(num_layers=2, student_width=8, teacher_width=16)
    hidden = (torch.zeros(3, 5, 8), torch.ones(3, 5, 8))
    projected = projector(hidden)
    assert len(projected) == 2
    assert projected[0].shape == (3, 5, 16)
    assert projected[1].shape == (3, 5, 16)
    assert projector.projections[0] is not projector.projections[1]


def test_masked_token_mse_ignores_padding() -> None:
    student = torch.tensor([[[1.0], [2.0], [100.0]]])
    teacher = torch.tensor([[[2.0], [4.0], [0.0]]])
    mask = torch.tensor([[1, 1, 0]])
    loss = masked_token_mse(student, teacher, mask)
    torch.testing.assert_close(loss, torch.tensor(2.5))


def test_hidden_state_loss_with_identity_projection_and_mapping() -> None:
    projector = HiddenStateProjector(num_layers=1, student_width=1, teacher_width=1)
    with torch.no_grad():
        projector.projections[0].weight.fill_(1.0)
        projector.projections[0].bias.fill_(0.0)
    student_hidden = (
        torch.zeros(1, 3, 1),  # embeddings are intentionally ignored
        torch.tensor([[[1.0], [2.0], [100.0]]]),
    )
    teacher_hidden = (
        torch.zeros(1, 3, 1),
        torch.zeros(1, 3, 1),
        torch.tensor([[[2.0], [4.0], [0.0]]]),
    )
    loss = hidden_state_loss(
        student_hidden,
        teacher_hidden,
        projector,
        attention_mask=torch.tensor([[1, 1, 0]]),
        layer_mapping=(2,),
    )
    torch.testing.assert_close(loss, torch.tensor(2.5), rtol=1e-6, atol=1e-6)


def test_masked_attention_mse_matches_hand_computed_value() -> None:
    student = torch.tensor(
        [[
            [[0.2, 0.8], [0.5, 0.5]],
            [[0.4, 0.6], [0.1, 0.9]],
        ]]
    )
    teacher = torch.tensor(
        [[
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ]]
    )
    mask = torch.tensor([[1, 1]])
    loss = masked_attention_mse(student, teacher, mask)
    # Head-averaged squared errors are (0.49, 0.49, 0.09, 0.09), mean 0.29.
    torch.testing.assert_close(loss, torch.tensor(0.29), rtol=1e-6, atol=1e-7)


def test_masked_attention_mse_allows_different_head_counts() -> None:
    student = torch.ones(1, 2, 2, 2) * 0.25
    teacher = torch.ones(1, 4, 2, 2) * 0.25
    loss = masked_attention_mse(student, teacher, torch.ones(1, 2, dtype=torch.long))
    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_attention_transfer_uses_layer_mapping() -> None:
    student_attentions = (torch.ones(1, 2, 2, 2) * 0.25,)
    teacher_attentions = (
        torch.zeros(1, 2, 2, 2),
        torch.ones(1, 2, 2, 2) * 0.25,
    )
    loss = attention_transfer_loss(
        student_attentions,
        teacher_attentions,
        attention_mask=torch.ones(1, 2, dtype=torch.long),
        layer_mapping=(2,),
    )
    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_attention_transfer_rejects_empty_attention_tuples() -> None:
    with pytest.raises(ValueError, match="eager attention"):
        attention_transfer_loss((), (torch.zeros(1, 1, 2, 2),), torch.ones(1, 2, dtype=torch.long))
