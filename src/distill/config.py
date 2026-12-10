"""Configuration objects for the distillation study.

The defaults are deliberately small enough to finish on an Apple M3 Pro while
still training every student/method combination on thousands of real SST-2
examples.  The quick configuration exercises the same code paths end to end.
"""

from __future__ import annotations

from dataclasses import dataclass


METHODS: tuple[str, ...] = ("ce", "logit", "hidden", "attention", "combined")
METHOD_LABELS: dict[str, str] = {
    "ce": "CE only",
    "logit": "Logit KD",
    "hidden": "Hidden KD",
    "attention": "Attention KD",
    "combined": "Combined KD",
}


@dataclass(frozen=True)
class StudentSpec:
    """Architecture of a randomly initialized BERT student."""

    name: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int

    @property
    def intermediate_size(self) -> int:
        """Return the feed-forward width used for this student."""

        return self.hidden_size * 4

    @property
    def label(self) -> str:
        """Return a compact human-readable architecture label."""

        return f"L{self.num_layers}-H{self.hidden_size}"


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable experiment configuration."""

    mode: str
    seed: int
    teacher_name: str
    tokenizer_name: str
    teacher_pretrained: bool
    train_examples: int
    eval_examples: int
    max_length: int
    batch_size: int
    eval_batch_size: int
    teacher_epochs: int
    student_epochs: int
    teacher_lr: float
    student_lr: float
    weight_decay: float
    warmup_ratio: float
    gradient_clip: float
    temperature: float
    alpha: float
    hidden_weight: float
    attention_weight: float
    latency_input_length: int
    latency_warmups: int
    latency_reps: int
    throughput_batch_size: int
    throughput_input_length: int
    throughput_warmups: int
    throughput_reps: int
    main_student: str
    students: tuple[StudentSpec, ...]
    sweep_temperatures: tuple[float, ...]
    sweep_alphas: tuple[float, ...]


FULL_STUDENTS: tuple[StudentSpec, ...] = (
    StudentSpec(name="l2h128", num_layers=2, hidden_size=128, num_attention_heads=2),
    StudentSpec(name="l2h256", num_layers=2, hidden_size=256, num_attention_heads=4),
    StudentSpec(name="l4h256", num_layers=4, hidden_size=256, num_attention_heads=4),
)


def full_config() -> ExperimentConfig:
    """Return the configuration used for the committed full experiment."""

    return ExperimentConfig(
        mode="full",
        seed=20261210,
        teacher_name="google/bert_uncased_L-4_H-512_A-8",
        tokenizer_name="google/bert_uncased_L-4_H-512_A-8",
        teacher_pretrained=True,
        train_examples=8192,
        eval_examples=872,
        max_length=64,
        batch_size=32,
        eval_batch_size=64,
        teacher_epochs=3,
        student_epochs=4,
        teacher_lr=5e-5,
        student_lr=5e-4,
        weight_decay=0.01,
        warmup_ratio=0.1,
        gradient_clip=1.0,
        temperature=4.0,
        alpha=0.7,
        hidden_weight=0.1,
        attention_weight=10.0,
        latency_input_length=32,
        latency_warmups=5,
        latency_reps=20,
        throughput_batch_size=32,
        throughput_input_length=32,
        throughput_warmups=3,
        throughput_reps=8,
        main_student="l2h256",
        students=FULL_STUDENTS,
        sweep_temperatures=(2.0, 4.0, 8.0),
        sweep_alphas=(0.3, 0.7),
    )


def quick_config() -> ExperimentConfig:
    """Return a tiny end-to-end configuration used by smoke tests.

    The quick teacher is randomly initialized so the smoke test does not depend
    on downloading pretrained weights.  It still uses the real SST-2 dataset,
    real tokenization, every loss path, benchmarks, charts, and the renderer.
    """

    quick_students = (FULL_STUDENTS[0], FULL_STUDENTS[1])
    return ExperimentConfig(
        mode="quick",
        seed=20261210,
        teacher_name="random-l2h256-teacher",
        tokenizer_name="google/bert_uncased_L-4_H-512_A-8",
        teacher_pretrained=False,
        train_examples=96,
        eval_examples=64,
        max_length=32,
        batch_size=16,
        eval_batch_size=32,
        teacher_epochs=1,
        student_epochs=1,
        teacher_lr=1e-3,
        student_lr=1e-3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        gradient_clip=1.0,
        temperature=4.0,
        alpha=0.7,
        hidden_weight=0.1,
        attention_weight=10.0,
        latency_input_length=16,
        latency_warmups=1,
        latency_reps=3,
        throughput_batch_size=8,
        throughput_input_length=16,
        throughput_warmups=1,
        throughput_reps=2,
        main_student="l2h256",
        students=quick_students,
        sweep_temperatures=(2.0, 4.0),
        sweep_alphas=(0.3, 0.7),
    )
