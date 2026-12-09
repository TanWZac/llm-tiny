# Decoder Transformer Training Design

## Intent

Extend `llm-tiny` from data and tokenizer preparation into a reproducible,
from-scratch decoder-only language-model training project. The goal is to
progress from a reliable tiny-fixture run to training on TinyStories and
improving the model until it can generate coherent short stories on the
available 4 GB laptop GPU.

## Current state

The repository already prepares and validates TinyStories data, fits a byte-level
BPE tokenizer using only the training split, and checks CUDA with a small
forward/backward operation. It has no Transformer, token-sequence packing,
training loop, checkpointing, model evaluation, generation, or training
benchmark. The committed fixture is for pipeline tests, not a meaningful
language-model quality assessment. See [README](../../../README.md),
[data decisions](../../data.md), and [milestone 1 review](../../milestone-1.md).

## Goals

- Implement a small, configurable decoder-only Transformer initialized from
  random weights, with hand-written causal-attention math using PyTorch tensor
  operations and autograd.
- Prove the training path on the existing tiny fixture before full-corpus work.
- Pack tokenized stories with EOS separators into fixed-length next-token
  windows, including windows that cross story boundaries.
- Save and resume training state, evaluate on development validation, and
  generate samples from fixed prompts.
- After the fixture gate succeeds, prepare the full pinned TinyStories corpus,
  measure GPU memory and throughput, and increase the training token budget
  based on those measurements.
- Compare progress using held-out loss/perplexity and samples from the same
  prompts at checkpoints. Human review of samples determines whether output is
  becoming coherent; no numeric coherence threshold is assumed before seeing
  results.
- Keep each stage testable and record the code state, configuration, data
  manifest, tokenizer identity, environment, seed, and token budget for
  experiments.

## Non-goals and anti-goals

- Do not use pretrained model weights or a prebuilt Transformer/attention
  implementation; the purpose is to learn how the decoder and training loop
  work.
- Do not treat fixture loss or fixture-generated stories as evidence of
  language quality or full-corpus performance.
- Do not use the final test partition for training, model selection, or
  checkpoint selection. Evaluate it once after decisions are fixed.
- Do not add distributed or multi-GPU training, deployment, or advanced
  experiment infrastructure unless separately justified.
- Do not claim that the proposed baseline fits or trains efficiently before
  measuring it on the target GPU.

## Approaches

1. **Staged implementation — selected.** First implement a small configurable
   model and training path that passes the fixture gate; then complete
   checkpoint/resume and profiling; finally prepare full TinyStories and run
   measured experiments. This gives an early, diagnosable result and limits
   confusion between model bugs, data-scale issues, and GPU constraints.
2. **Full trainer before the first run.** Build the complete model, trainer,
   evaluation, checkpointing, and benchmark system before trying training.
   This is more cohesive up front but delays feedback and makes early failures
   harder to isolate. It does not fit the requested fixture-first progression.

## Agreed design

### Model and training

- Implement custom decoder blocks with causal self-attention math, learned
  position embeddings, residual paths, pre-normalization, and a GELU MLP, using
  PyTorch tensors/autograd. Use the actual vocabulary size from the saved
  tokenizer.
- Provide a deliberately small smoke configuration. Separately measure the
  README's proposed baseline: 6 layers, hidden size 384, 6 attention heads,
  GELU MLP size 1,536, context length 256, learned positions, and tied
  embeddings. Treat those baseline values as candidates pending memory and
  throughput measurements.
- Train next-token predictions over EOS-separated fixed-length windows.
  Keep the smoke configuration and training parameters configurable.
- Include a fixture success gate: finite training and validation losses,
  demonstrable training-loss reduction on a tiny batch, and checkpoint
  save/reload-resume. Generated fixture text is diagnostic only.
- Add fuller checkpoint/resume and performance measurements in the next stage.
  Profile GPU memory and tokens/second before choosing the full-data token
  budget. Mixed-precision comparisons can follow controlled measurement rather
  than being assumed to improve performance.

### Data and evaluation

- Use the existing tokenizer artifact and its actual vocabulary size. Do not
  retrain it for comparable runs.
- The fixture run precedes full-corpus work. After it passes, use the existing
  pinned fetch/prepare pipeline to create the full TinyStories data and tokenizer
  artifacts, preserving source attribution and license notices.
- Use training data for optimization and development validation for model
  selection. Track validation loss/perplexity and generate from fixed prompts
  at checkpoints for human coherence review.
- Preserve the final test split untouched until model and experiment choices
  are fixed; use it for one final evaluation.

### Stages

1. **Fixture gate:** implement the configurable model, packed token batches,
   next-token objective, minimal training/evaluation loop, and checkpoint
   round-trip; verify causal masking, target alignment, gradients, loss
   reduction, and the fixture success gate.
2. **Checkpoint and profiling:** strengthen reliable resume, record reproducible
   run metadata, and measure throughput/memory for the smoke model and proposed
   baseline on the 4 GB GPU.
3. **Full-data experiment:** prepare full TinyStories, fit and preserve its
   tokenizer artifact, choose token budget from measurements, train from random
   initialization, and compare validation metrics and fixed-prompt samples.
   Evaluate the final test split only once after choices are fixed.

## Constraints

- Follow the repository's Python 3.12 and PyTorch dependency conventions.
- The target device is the NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM; current
  CUDA environment validation is not a model throughput or memory benchmark.
- Full-corpus preparation needs several GB of disk space. Training, data, and
  tokenizer outputs must not overwrite existing artifacts.
- Training begins from random weights; no code commit, push, or deployment is
  implied by this design.

## Left to the implementation plan

The plan should specify module boundaries, configuration fields, default smoke
dimensions and training parameters, sequence-batch construction, checkpoint
contents and atomicity, fixed generation prompts and decoding controls, and
focused tests for each stage. The implementer should use simple PyTorch
conventions where this design does not constrain a choice, and measure rather
than assume GPU performance.
