# Decoder Transformer Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a reproducible decoder-only language model from random weights, first validating the training loop on the tiny fixture and then scaling to TinyStories on the 4 GB GPU.

**Architecture:** Add a configurable pre-norm decoder Transformer with hand-coded causal attention, a disk-backed EOS-separated token stream, and a next-token trainer with validation and resumable checkpoints. Implement in stages: fixture correctness, checkpoint/profiling, then an approved full-data experiment evaluated by held-out metrics and fixed-prompt samples.

**Tech Stack:** Python 3.12, PyTorch (`torch>=2.6,<3`), existing Hugging Face Tokenizers, NumPy memmap for disk-backed token IDs, pytest.

**Spec:** [2026-11-11-decoder-transformer-training-design.md](../specs/2026-11-11-decoder-transformer-training-design.md)

## Global Constraints

- Follow the repository's Python 3.12 and PyTorch dependency conventions.
- The target device is the NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM; current CUDA environment validation is not a model throughput or memory benchmark.
- Full-corpus preparation needs several GB of disk space. Training, data, and tokenizer outputs must not overwrite existing artifacts.
- Training begins from random weights; no code commit, push, or deployment is implied by this design.
- Do not use pretrained model weights or a prebuilt Transformer/attention implementation.
- Do not use the final test partition for training, model selection, or checkpoint selection. Evaluate it once after decisions are fixed.

## Review Focus

- A tokenizer/data artifact mismatch or token ID outside the disk format's supported range must fail before training; pin this in Task 2 with `test_encode_split_rejects_mismatched_manifest_and_out_of_range_ids`.
- EOS at or across a window boundary must remain a next-token target with no alignment shift; pin this in Task 2 with `test_windows_preserve_eos_and_next_token_alignment`.
- Invalid model dimensions and sequences exceeding positional capacity must raise a clear error; pin this in Task 1 with `test_decoder_rejects_invalid_dimensions_and_overlong_inputs`.
- A checkpoint with a different config, training-data identity, or tokenizer identity must not silently resume; pin this in Task 4 with `test_resume_rejects_incompatible_run_identity`.
- The final test partition must not be read during training or model selection; pin this in Task 3 with `test_training_never_reads_final_test_split`.

---

## File Structure

- `src/llm_tiny/model.py` — validated decoder configuration, decoder blocks, and next-token logits.
- `src/llm_tiny/training_data.py` — tokenizer-backed encoding to an atomic disk artifact and fixed-length token windows.
- `src/llm_tiny/train.py` — training/evaluation steps, loss, optimizer, checkpoint round-trip, and CLI.
- `src/llm_tiny/benchmark.py` — warmup-aware step timing and device memory/throughput report.
- `src/llm_tiny/generate.py` — deterministic prompt-based sample generation for checkpoint comparison.
- `configs/tinystories.toml` — smoke and baseline model settings plus training and generation defaults.
- `tests/test_model.py`, `tests/test_training_data.py`, `tests/test_training.py`, `tests/test_benchmark.py` — focused CPU tests for each component.
- `README.md` and `docs/milestone-1.md` — runnable commands, stage results, and remaining experiment notes.

### Task 1: Implement the configurable decoder model

**Files:**
- Create: `src/llm_tiny/model.py`
- Modify: `configs/tinystories.toml`
- Create: `tests/test_model.py`

**Interfaces:**
- Produces `DecoderConfig(vocab_size: int, d_model: int, n_layers: int, n_heads: int, ffn_dim: int, max_seq_len: int, tie_embeddings: bool = True)`.
- Produces `DecoderLM(config: DecoderConfig)`, an `nn.Module` whose `forward(input_ids: torch.LongTensor) -> torch.FloatTensor` returns logits shaped `[batch, sequence, vocab_size]`.
- Attention uses explicit Q/K/V projections, scaled dot-product scores, a causal mask, and softmax; do not call `nn.Transformer`, `nn.MultiheadAttention`, or scaled-dot-product attention APIs.
- Smoke dimensions: 2 layers, `d_model=64`, 4 heads, `ffn_dim=128`, `max_seq_len=64`.
- Baseline dimensions: 6 layers, `d_model=384`, 6 heads, `ffn_dim=1536`, `max_seq_len=256`, learned positions, tied embeddings.
- `vocab_size` is read from the saved tokenizer manifest at runtime, not duplicated in TOML.

- [ ] **Step 1: Write failing model tests**
  - `test_decoder_logits_shape`: batch 2 and length 16 produce `[2, 16, vocab_size]`.
  - `test_decoder_is_causal`: with dropout disabled, changing tokens strictly after position `i` leaves logits through `i` unchanged.
  - `test_decoder_backward_has_finite_gradients`: every trainable parameter receives finite gradients from a scalar loss.
  - `test_decoder_rejects_invalid_dimensions_and_overlong_inputs`: reject `d_model % n_heads != 0` and sequence length greater than `max_seq_len`.
- [ ] **Step 2: Run `pytest tests/test_model.py -q` and confirm the tests fail because the model API is absent.**
- [ ] **Step 3: Implement `DecoderConfig` and `DecoderLM`** with learned token/position embeddings, pre-normalized residual blocks, hand-coded causal attention, GELU MLPs, and tied token embedding/output weights.
- [ ] **Step 4: Run `pytest tests/test_model.py -q`; all model shape, causal, gradient, and invalid-input tests pass.**

### Task 2: Create EOS-preserving disk-backed token windows

**Files:**
- Create: `src/llm_tiny/training_data.py`
- Create: `tests/test_training_data.py`

**Interfaces:**
- `encode_split(data_path: Path, tokenizer_path: Path, tokenizer_manifest_path: Path, output_dir: Path) -> dict` writes an atomic split artifact with token IDs in `uint16` binary form and a JSON manifest.
- The manifest records token count, source-split SHA-256, tokenizer SHA-256, actual vocabulary size, token dtype, and special-token IDs.
- Reject vocabularies above 65,536 tokens, checksum mismatches, missing split files, and pre-existing output directories. Encode each JSONL story with the saved tokenizer so its configured post-processor appends exactly one EOS.
- `TokenWindowDataset(token_path: Path, token_count: int, sequence_length: int)` yields `(input_ids, target_ids)` as `torch.LongTensor` pairs. For window start `i`, inputs are tokens `[i:i+L]`, targets are `[i+1:i+L+1]`; windows advance by `L`, may cross EOS/story boundaries, and discard only a final incomplete target window.

- [ ] **Step 1: Write failing tests** for manifest/tokenizer identity checks, out-of-range vocabulary rejection, EOS-preserving encoding, cross-boundary next-token alignment, and predictable handling of a final incomplete window.
- [ ] **Step 2: Run `pytest tests/test_training_data.py -q` and confirm failures identify the missing encoding and dataset APIs.**
- [ ] **Step 3: Implement atomic `encode_split` and memory-mapped `TokenWindowDataset`** without loading the complete full-corpus token stream into RAM.
- [ ] **Step 4: Run `pytest tests/test_training_data.py -q`; assert exact input and target IDs for windows spanning an EOS boundary.**

### Task 3: Train and validate on the fixture

**Files:**
- Create: `src/llm_tiny/train.py`
- Modify: `configs/tinystories.toml`
- Create: `tests/test_training.py`

**Interfaces:**
- `select_device(name: str, require_cuda: bool = False) -> torch.device` supports explicit CPU/CUDA and an auto choice; a missing required CUDA device raises `RuntimeError`.
- `train(config: dict, data_dir: Path, tokenizer_dir: Path, output_dir: Path, device: torch.device) -> dict` encodes train/validation splits, trains from a seeded random initialization, evaluates validation loss, and saves a smoke checkpoint and run manifest.
- Use next-token cross entropy, AdamW, microbatch size 2, gradient accumulation 1, learning rate `3e-4`, and 50 smoke optimizer steps. All values remain configurable.
- A smoke checkpoint stores model and optimizer states, step, model/training configuration, and Python/PyTorch RNG state. Checkpoint output is written through a temporary file and atomically replaced.
- `main()` exposes `python -m llm_tiny.train --config ... --data ... --tokenizer ... --output ... [--device auto|cpu|cuda]`.

- [ ] **Step 1: Write failing tests** for correct shifted cross-entropy targets, finite train/validation losses, a falling tiny-batch training loss, checkpoint save/reload producing identical logits, CPU/missing-CUDA device selection, and a training run that succeeds when the final test file is absent.
- [ ] **Step 2: Run `pytest tests/test_training.py -q` and confirm the missing training/device/checkpoint APIs cause expected failures.**
- [ ] **Step 3: Implement device selection, seeded fixture training, validation, and atomic checkpoint round-trip** using Tasks 1 and 2 interfaces.
- [ ] **Step 4: Run `pytest tests/test_model.py tests/test_training_data.py tests/test_training.py -q`; all pass on CPU.**
- [ ] **Step 5: Run the fixture training CLI with a new temporary output directory on CUDA; verify finite train/validation losses, reduced tiny-batch loss, and a readable checkpoint.**

### Task 4: Add reliable resume, generation, and GPU profiling

**Files:**
- Modify: `src/llm_tiny/train.py`
- Create: `src/llm_tiny/generate.py`
- Create: `src/llm_tiny/benchmark.py`
- Modify: `configs/tinystories.toml`
- Create: `tests/test_benchmark.py`
- Modify: `tests/test_training.py`

**Interfaces:**
- Resume accepts only checkpoints whose model config, training split hash, and tokenizer hash match the requested run; it restores optimizer and RNG state before the next update.
- `generate(model: DecoderLM, tokenizer_path: Path, prompt: str, max_new_tokens: int, temperature: float = 0.8, top_k: int = 50) -> str` samples autoregressively and stops at EOS or the configured token limit.
- `benchmark(config: dict, tokenizer_manifest_path: Path, device: torch.device, warmup_steps: int, measured_steps: int) -> dict` reports device, model shape, peak allocated VRAM, free/total VRAM, measured tokens/second, and elapsed time. CUDA measurements synchronize before and after the timed region.
- Fixed comparison prompts are stored in the TOML config; use the same prompts and decoding settings for each checkpoint.

- [ ] **Step 1: Write failing tests** for incompatible-resume rejection, deterministic CPU resume equivalence, EOS/limit termination in generation, and benchmark result fields using a small CPU model.
- [ ] **Step 2: Run the focused tests and confirm they fail for the missing resume validation, generation, and benchmark interfaces.**
- [ ] **Step 3: Implement identity-checked resume, fixed-prompt generation, and warmup-aware profiling.**
- [ ] **Step 4: Run `pytest tests/test_training.py tests/test_benchmark.py -q`; assert resume equivalence and exact benchmark schema.**
- [ ] **Step 5: Profile the smoke model and the documented 6-layer baseline on the RTX 3050; report measured tokens/second and peak VRAM, and explicitly report OOM or unsupported configurations rather than claiming success.**
- [ ] **Step 6: Use the measurements to recommend a full-data token budget and estimated runtime; present both to the user and wait for approval before starting a longer training run.**

### Task 5: Run and document the first full TinyStories experiment

**Files:**
- Modify: `README.md`
- Modify: `docs/milestone-1.md`
- Create at runtime only: `data/raw/`, `data/tinystories/`, `artifacts/tokenizer-8192/`, and a new run directory under `artifacts/`

**Interfaces:**
- Reuse the existing `llm_tiny.data fetch`, `prepare`, and `llm_tiny.tokenizer` commands; do not replace their behavior.
- Consume the approved token budget and estimated runtime from Task 4. Train from random weights and preserve the generated run manifest, checkpoint, validation metrics, and fixed-prompt samples.
- The generated final test split remains untouched until the model and experiment choices are fixed, then is evaluated once.

- [ ] **Step 1: Confirm required disk space and that all runtime output directories are new; run the existing full-corpus fetch, prepare, and tokenizer commands.**
- [ ] **Step 2: Verify source checksums, nonempty splits, split disjointness, tokenizer/data hashes, actual vocabulary size, and source-license attribution in the generated manifests.**
- [ ] **Step 3: After the user's Task 4 approval, train for the approved token budget and retain the run manifest, checkpoint, validation loss/perplexity, throughput, peak VRAM, and fixed-prompt generations.**
- [ ] **Step 4: Once model choices are fixed, evaluate the final test split once and record it separately from development-validation results.**
- [ ] **Step 5: Document exact reproduction commands, configuration/data/tokenizer identities, code state, device/software versions, observed metrics, generated sample paths, and limitations; do not claim coherent output unless the samples support it.**
- [ ] **Step 6: Run `pytest` and the documented fixture smoke run; verify both pass without overwriting existing artifacts.**

## Plan self-review

- **Spec coverage:** custom model and causal masking (Task 1); EOS packing and next-token alignment (Task 2); fixture train/validation, loss reduction, and checkpoint round-trip (Task 3); resume identity, fixed-prompt generation, and profiling (Task 4); full data, user-approved training budget, final-test isolation, and reproducibility notes (Task 5).
- **Step scan:** Each task has a failing-test step, implementation step, and passing verification. Long-running full-corpus work is gated by fresh-path/disk checks and explicit user approval after profiling.
- **Type consistency:** `DecoderConfig` feeds `DecoderLM`; `encode_split` feeds `TokenWindowDataset`; `train` consumes those artifacts and emits the checkpoint/run manifest used by resume, generation, and benchmark commands.
- **Review Focus tests:** Manifest mismatch, EOS alignment, invalid dimensions, resume identity, and final-test isolation are pinned in their owning tasks. CPU/CUDA selection is also covered by Task 3.
- **Proportion:** Five staged tasks cover model, data, training, profiling/evaluation, and one full-data experiment without adding deployment or distributed-training infrastructure.
