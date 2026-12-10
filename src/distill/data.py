"""SST-2 loading, deterministic subsetting, tokenization and batching."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncodedExample:
    """One tokenized classification example."""

    input_ids: tuple[int, ...]
    label: int


@dataclass(frozen=True)
class TokenizedClassificationDataset(Dataset[dict[str, Any]]):
    """Immutable in-memory dataset of tokenized examples."""

    examples: tuple[EncodedExample, ...]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        return {"input_ids": example.input_ids, "label": example.label}


@dataclass(frozen=True)
class SST2Data:
    """Tokenized SST-2 train/validation splits and tokenizer metadata."""

    train: TokenizedClassificationDataset
    validation: TokenizedClassificationDataset
    tokenizer_name: str
    vocab_size: int
    pad_token_id: int
    train_source_rows: int
    validation_source_rows: int


def _select_rows(hf_dataset: Any, rows: int, seed: int) -> Any:
    """Select a deterministic random subset of a Hugging Face dataset."""

    if rows >= len(hf_dataset):
        return hf_dataset
    rng = np.random.default_rng(seed)
    indices = sorted(rng.permutation(len(hf_dataset))[:rows].tolist())
    return hf_dataset.select(indices)


def _tokenize_rows(
    hf_dataset: Any,
    tokenizer: Any,
    max_length: int,
) -> TokenizedClassificationDataset:
    """Tokenize a Hugging Face dataset into immutable examples."""

    sentences = list(hf_dataset["sentence"])
    labels = list(hf_dataset["label"])
    encoded = tokenizer(
        sentences,
        truncation=True,
        max_length=max_length,
        padding=False,
        add_special_tokens=True,
    )
    examples = tuple(
        EncodedExample(input_ids=tuple(int(token) for token in ids), label=int(label))
        for ids, label in zip(encoded["input_ids"], labels, strict=True)
    )
    return TokenizedClassificationDataset(examples=examples)


def load_sst2(
    *,
    cache_dir: Path,
    tokenizer_name: str,
    train_examples: int,
    eval_examples: int,
    max_length: int,
    seed: int,
) -> SST2Data:
    """Load and tokenize SST-2 with deterministic train/validation subsets."""

    dataset_cache = cache_dir / "datasets"
    model_cache = cache_dir / "models"
    dataset_cache.mkdir(parents=True, exist_ok=True)
    model_cache.mkdir(parents=True, exist_ok=True)
    LOGGER.info("loading SST-2 from nyu-mll/glue")
    raw = load_dataset("nyu-mll/glue", "sst2", cache_dir=str(dataset_cache))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=str(model_cache))
    if tokenizer.pad_token_id is None:
        raise ValueError(f"tokenizer {tokenizer_name!r} does not define a pad token")

    train_source_rows = len(raw["train"])
    validation_source_rows = len(raw["validation"])
    train_subset = _select_rows(raw["train"], train_examples, seed)
    validation_subset = _select_rows(raw["validation"], eval_examples, seed + 1)
    train = _tokenize_rows(train_subset, tokenizer, max_length)
    validation = _tokenize_rows(validation_subset, tokenizer, max_length)
    LOGGER.info(
        "tokenized SST-2: train=%d/%d validation=%d/%d max_length=%d",
        len(train),
        train_source_rows,
        len(validation),
        validation_source_rows,
        max_length,
    )
    return SST2Data(
        train=train,
        validation=validation,
        tokenizer_name=tokenizer_name,
        vocab_size=int(tokenizer.vocab_size),
        pad_token_id=int(tokenizer.pad_token_id),
        train_source_rows=train_source_rows,
        validation_source_rows=validation_source_rows,
    )


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Yield length-homogeneous batches in a randomized order.

    SST-2 lengths vary widely.  Grouping nearby lengths reduces wasted padding
    (and therefore wall time) while preserving random batch order.  Indices are
    first shuffled inside large "mega batches", sorted locally by length, split
    into batches, and the resulting batches are then shuffled.  Each iteration
    uses a fresh deterministic epoch seed.
    """

    def __init__(
        self,
        lengths: tuple[int, ...],
        batch_size: int,
        seed: int,
        mega_batch_factor: int = 50,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if mega_batch_factor <= 0:
            raise ValueError("mega_batch_factor must be positive")
        self.lengths = tuple(int(length) for length in lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.mega_batch_factor = mega_batch_factor
        self.epoch = 0

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        lengths = np.asarray(self.lengths, dtype=np.int32)
        shuffled = rng.permutation(len(self.lengths))
        mega_size = self.batch_size * self.mega_batch_factor
        batches: list[list[int]] = []
        for mega_start in range(0, len(shuffled), mega_size):
            mega = shuffled[mega_start : mega_start + mega_size]
            locally_sorted = mega[np.argsort(lengths[mega], kind="stable")]
            for start in range(0, len(locally_sorted), self.batch_size):
                batch = [int(index) for index in locally_sorted[start : start + self.batch_size]]
                if batch:
                    batches.append(batch)
        for batch_index in rng.permutation(len(batches)):
            yield batches[int(batch_index)]


def collate_examples(
    batch: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Dynamically pad a batch of variable-length tokenized examples."""

    if not batch:
        raise ValueError("cannot collate an empty batch")
    max_batch_length = max(len(item["input_ids"]) for item in batch)
    input_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    labels: list[int] = []
    for item in batch:
        ids = list(item["input_ids"])
        padding = max_batch_length - len(ids)
        input_rows.append(ids + [pad_token_id] * padding)
        mask_rows.append([1] * len(ids) + [0] * padding)
        labels.append(int(item["label"]))
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def make_dataloader(
    dataset: TokenizedClassificationDataset,
    *,
    batch_size: int,
    pad_token_id: int,
    shuffle: bool,
    seed: int,
    length_grouped: bool = False,
) -> DataLoader[dict[str, torch.Tensor]]:
    """Create a deterministic single-process data loader.

    When ``length_grouped`` is true, a custom batch sampler minimizes padding
    while retaining deterministic random batch order across epochs.
    """

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    collate = lambda batch: collate_examples(batch, pad_token_id)  # noqa: E731
    if length_grouped:
        lengths = tuple(len(example.input_ids) for example in dataset.examples)
        sampler = LengthGroupedBatchSampler(lengths=lengths, batch_size=batch_size, seed=seed)
        return DataLoader(dataset, batch_sampler=sampler, num_workers=0, collate_fn=collate)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        collate_fn=collate,
    )
