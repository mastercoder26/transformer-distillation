"""Small unit tests for batching and evaluation helpers."""

from __future__ import annotations

import torch

from distill.data import (
    EncodedExample,
    LengthGroupedBatchSampler,
    TokenizedClassificationDataset,
    collate_examples,
    make_dataloader,
)
from distill.evaluation import fixed_length_input, prediction_agreement


def tiny_dataset() -> TokenizedClassificationDataset:
    return TokenizedClassificationDataset(
        examples=(
            EncodedExample(input_ids=(101, 200, 102), label=1),
            EncodedExample(input_ids=(101, 300, 400, 500, 102), label=0),
        )
    )


def test_collate_dynamically_pads_to_longest_example() -> None:
    dataset = tiny_dataset()
    batch = collate_examples([dataset[0], dataset[1]], pad_token_id=0)
    assert batch["input_ids"].shape == (2, 5)
    assert batch["attention_mask"].shape == (2, 5)
    assert batch["input_ids"][0].tolist() == [101, 200, 102, 0, 0]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0]
    assert batch["labels"].tolist() == [1, 0]


def test_dataloader_is_deterministic_for_same_seed() -> None:
    dataset = tiny_dataset()
    first = make_dataloader(dataset, batch_size=1, pad_token_id=0, shuffle=True, seed=7)
    second = make_dataloader(dataset, batch_size=1, pad_token_id=0, shuffle=True, seed=7)
    first_order = [int(batch["labels"][0]) for batch in first]
    second_order = [int(batch["labels"][0]) for batch in second]
    assert first_order == second_order


def test_length_grouped_sampler_is_deterministic_and_complete() -> None:
    lengths = (2, 20, 3, 19, 2, 18, 4, 17)
    first = list(LengthGroupedBatchSampler(lengths, batch_size=2, seed=11, mega_batch_factor=4))
    second = list(LengthGroupedBatchSampler(lengths, batch_size=2, seed=11, mega_batch_factor=4))
    assert first == second
    assert sorted(index for batch in first for index in batch) == list(range(len(lengths)))
    assert all(len(batch) <= 2 for batch in first)


def test_fixed_length_input_pads_and_truncates() -> None:
    dataset = tiny_dataset()
    padded = fixed_length_input(dataset, sequence_length=5, pad_token_id=0)
    truncated = fixed_length_input(dataset, sequence_length=2, pad_token_id=0)
    assert padded["input_ids"].tolist() == [[101, 200, 102, 0, 0]]
    assert padded["attention_mask"].tolist() == [[1, 1, 1, 0, 0]]
    assert truncated["input_ids"].tolist() == [[101, 200]]
    assert truncated["attention_mask"].tolist() == [[1, 1]]


def test_prediction_agreement() -> None:
    assert prediction_agreement((1, 0, 1, 1), (1, 1, 1, 0)) == 0.5


def test_prediction_agreement_rejects_length_mismatch() -> None:
    try:
        prediction_agreement((1,), (1, 2))
    except ValueError as exc:
        assert "equal lengths" in str(exc)
    else:
        raise AssertionError("length mismatch should raise ValueError")
