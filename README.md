# Transformer Knowledge Distillation

A measured comparison of five ways to train small, randomly initialized BERT students on SST-2: cross-entropy only, logit knowledge distillation, hidden-state matching, attention transfer, and a combined objective. The teacher is a pretrained `google/bert_uncased_L-4_H-512_A-8` encoder fine-tuned in this repository.

![Measured six-panel distillation dashboard](results/dashboard.png)

## Headline results

The committed full run used an Apple M3 Pro (MPS, fp32), seed `20261210`, 8,192 of 67,349 SST-2 training rows (12.16%) and all 872 validation rows. It completed in **21.78 minutes** of measured wall time.

- Teacher: **83.49%** dev accuracy, 28,764,674 parameters.
- Main student (`L2-H256`, 9,493,250 parameters): **79.59%** dev accuracy with logit KD versus **78.10%** for the CE-only control, a measured gain of **1.49 points**.
- The same student is **3.03x smaller** by parameters/serialized size, has **3.60x lower** median CPU batch-1 latency, and reaches **4.52x higher** fixed-shape MPS throughput than the teacher, while retaining **95.33%** of teacher accuracy.
- On the largest student (`L4-H256`), combined KD improved accuracy from **75.69%** to **79.36%**, closing **47.06%** of the teacher-to-CE accuracy gap.
- The best sweep cell for the main student was **T=8, alpha=0.7: 79.93%** dev accuracy; the default T=4, alpha=0.7 cell measured 79.59%. This is a single-seed difference, not a significance result.

## Experimental method

### Data and optimization scale

- Dataset: SST-2 from `nyu-mll/glue` on Hugging Face.
- Tokenizer/model cache: downloaded at run time into ignored `data/raw/` files.
- Train subset: a deterministic random subset of 8,192 rows; validation: all 872 rows.
- Tokenization: BERT WordPiece, maximum length 64, dynamic padding. Length-grouped batches reduce padding waste while retaining randomized batch order.
- Batch size: 32; fp32 throughout; no automatic mixed precision.
- Teacher: 3 epochs, learning rate 5e-5.
- Students: 4 epochs, learning rate 5e-4.
- AdamW with weight decay 0.01, 10% linear warmup followed by linear decay, and gradient clipping at 1.0.
- Every method for a given student uses the same seed, initial student weights and batch order, making the comparison as controlled as possible in a single-seed study.
- After each epoch the dev set was evaluated and the best-dev checkpoint was restored at the end. This is disclosed as a limitation below because the same dev set is also reported.

### Models

| Model | Architecture | Parameters | Serialized state dict |
|---|---|---:|---:|
| Teacher | L4-H512-A8 pretrained encoder | 28,764,674 | 109.8 MiB |
| Student `l2h128` | L2-H128-A2, random init | 4,337,026 | 16.6 MiB |
| Student `l2h256` | L2-H256-A4, random init | 9,493,250 | 36.2 MiB |
| Student `l4h256` | L4-H256-A4, random init | 11,072,770 | 42.3 MiB |

The auxiliary hidden-state projection layers are training-only and are not counted as inference parameters. Their sizes are recorded separately in `results/metrics.json`.

### Distillation objectives

The implemented methods are:

1. **CE only**: ordinary cross-entropy on gold labels.
2. **Logit KD**: `(1 - alpha) * CE + alpha * T^2 * KL(teacher_T || student_T)`, with default T=4 and alpha=0.7.
3. **Hidden KD**: `CE + 0.1 * masked MSE` between teacher hidden states and learned per-layer linear projections of student hidden states. For two-layer students the proportional teacher-layer map is `(2, 4)`; for the four-layer student it is `(1, 2, 3, 4)`.
4. **Attention KD**: `CE + 10 * masked MSE` between head-averaged student and teacher attention matrices at valid query/key positions, using the same layer mapping.
5. **Combined**: CE plus the logit, hidden and attention terms with the same weights.

The temperature/alpha sweep covers T in `{2, 4, 8}` and alpha in `{0.3, 0.7}` on the `l2h256` student. The default T=4/alpha=0.7 cell is reused from the main logit run rather than retrained.

### Inference measurement protocol

- CPU latency: median of 20 batch-1 forward passes on CPU, sequence length 32, using a real validation input, after 5 warmup passes.
- Accelerator throughput: fixed random-token shape, batch 32 x sequence 32, 8 measured repetitions after 3 warmups on the selected accelerator (MPS for the committed run).
- The inference architecture does not depend on the training method, so benchmarks are measured once per student architecture using the CE-only trained model, plus once for the teacher.
- Serialized size is the exact byte length of `torch.save(model.state_dict())` in fp32.

## Measured results

### Main student: `l2h256`

| Method | Dev accuracy | Teacher agreement | Restored best epoch |
|---|---:|---:|---:|
| CE only | 78.10% | 80.39% | 4 |
| Logit KD | **79.59%** | **84.40%** | 4 |
| Hidden KD | 76.95% | 80.62% | 4 |
| Attention KD | 77.87% | 81.31% | 4 |
| Combined KD | 79.13% | 84.17% | 3 |

Logit KD is the best objective for this student. Hidden-state matching alone hurt accuracy at this scale, while combined KD recovered most but not all of the logit-KD gain. Teacher agreement tracks accuracy closely for logit and combined KD.

### Accuracy by student size

| Student | CE-only dev acc | Best KD dev acc | Best KD method | Teacher dev acc |
|---|---:|---:|---|---:|
| `l2h128` | 77.98% | **79.93%** | logit | 83.49% |
| `l2h256` | 78.10% | **79.59%** | logit | 83.49% |
| `l4h256` | 75.69% | **79.36%** | combined | 83.49% |

The deeper `l4h256` student was hardest to optimize with CE alone, but benefited the most from distillation. Combined KD closed 47.06% of its teacher-to-CE gap; logit KD closed 35.42% of the gap for `l2h128` and 27.66% for `l2h256`.

### Temperature and alpha sweep (`l2h256`, logit KD)

| Alpha | T=2 | T=4 | T=8 |
|---|---:|---:|---:|
| 0.3 | 79.47% | 78.44% | 78.67% |
| 0.7 | 79.36% | 79.59% | **79.93%** |

Higher distillation weight was consistently better in this small sweep. At alpha 0.7, T=8 was best; at alpha 0.3, T=2 was best. These are adjacent single-seed measurements and should not be interpreted as statistically significant rankings.

### Inference efficiency

| Model | Parameters | CPU batch-1 latency, median | MPS throughput | Serialized size |
|---|---:|---:|---:|---:|
| L2-H128 | 4,337,026 | 0.520 ms | 18,953 examples/s | 16.6 MiB |
| L2-H256 | 9,493,250 | 1.131 ms | 10,521 examples/s | 36.2 MiB |
| L4-H256 | 11,072,770 | 1.622 ms | 6,704 examples/s | 42.3 MiB |
| Teacher L4-H512 | 28,764,674 | 4.073 ms | 2,326 examples/s | 109.8 MiB |

## Repository layout

```text
src/distill/
  config.py               immutable experiment/student configuration
  data.py                 SST-2 loading, tokenization, length-grouped batching
  models.py               teacher/student construction and size accounting
  losses.py               logit, hidden, attention and combined KD losses
  trainer.py              teacher fine-tuning and student distillation loops
  evaluation.py           accuracy, agreement, CPU latency, accelerator throughput
  experiment.py           full experiment orchestration
  experiment_records.py   JSON metric-record construction
  charts.py               six-panel chart-data construction
experiments/run_all.py    single experiment entry point
scripts/render_dashboard.py  verbatim shared renderer
tests/                    unit tests plus quick end-to-end smoke test
results/                  committed measured metrics and dashboard artifacts
```

## Reproduce

Using the provided/shared Python 3.12 environment:

```bash
cd transformer-distillation
uv pip install --python /tmp/projects1-venv/bin/python -e '.[dev]'
/tmp/projects1-venv/bin/python -m pytest -q
/tmp/projects1-venv/bin/python experiments/run_all.py --quick
/tmp/projects1-venv/bin/python experiments/run_all.py --full
```

Useful options:

```bash
# auto is cuda -> mps -> cpu; explicit overrides are also supported
/tmp/projects1-venv/bin/python experiments/run_all.py --full --device mps
/tmp/projects1-venv/bin/python experiments/run_all.py --quick --device cpu

# write artifacts somewhere other than results/ (used by the smoke test)
/tmp/projects1-venv/bin/python experiments/run_all.py --quick --results-dir /tmp/distill-smoke-results
```

`--quick` uses a tiny randomly initialized teacher and very small data subsets solely to exercise the pipeline within the test-time budget; its numbers are smoke-test artifacts and are not scientifically meaningful. `--full` performs the pretrained-teacher experiment whose results are committed here. A fresh full run downloads the public SST-2 data and teacher weights on first use.

## Limitations

- **Single seed per student.** There are no confidence intervals or significance tests; small method differences may be noise.
- **Dev-set checkpoint selection.** The best checkpoint was selected on the same SST-2 validation split that is reported, so the numbers are mildly optimistic and there is no independent test evaluation.
- **Small training subset.** Only 12.16% of SST-2 training rows were used to keep the full suite near the 25-minute target on a shared M3 Pro. Results are not comparable to full-data SST-2 fine-tuning literature without rerunning at that scale.
- **One teacher and one task.** The study covers one English binary sentiment task and one small BERT teacher; conclusions may not transfer to other domains, teachers or student architectures.
- **One variant per intermediate representation loss.** Hidden matching uses masked MSE with learned projections and attention transfer uses head-averaged masked MSE. Other normalization, KL or layer-weighting variants may behave differently.
- **Hardware-dependent efficiency numbers.** CPU latency and MPS throughput were measured on a shared Apple M3 Pro using fixed sequence shapes. Absolute values will vary with hardware, load, PyTorch version and batch shape.
- **Shared-machine wall times.** Per-run training wall times in `metrics.json` include noise from concurrent jobs. They are faithful measurements of this run, not controlled benchmark constants.

## References and sources

- Hinton, Vinyals and Dean, *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531 — temperature-scaled logit KD and the `T^2` gradient correction: <https://arxiv.org/abs/1503.02531>
- Jiao et al., *TinyBERT: Distilling BERT for Natural Language Understanding*, arXiv:1909.10351 — layer-mapped hidden/attention distillation inspiration: <https://arxiv.org/abs/1909.10351>
- Zagoruyko and Komodakis, *Paying More Attention to Attention*, arXiv:1612.03928 — attention transfer motivation: <https://arxiv.org/abs/1612.03928>
- Wang et al., *GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding*, arXiv:1804.07461 — benchmark source: <https://arxiv.org/abs/1804.07461>
- Socher et al., *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank* — SST dataset paper: <https://aclanthology.org/D13-1170/>
- Teacher weights/config: <https://huggingface.co/google/bert_uncased_L-4_H-512_A-8>
