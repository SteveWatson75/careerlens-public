# CareerLens — Local Model Performance Baseline

## Purpose

Establish the technical performance of the unmodified base model before introducing assessment prompts, retrieval or fine-tuning.

## Environment

All values below were measured on 2026-11-29. Values marked "unknown" were not available from local metadata and were not estimated.

| Property        | Value                       |
| --------------- | --------------------------- |
| Hardware        | MacBook Pro M1              |
| Unified memory  | 16 GB                       |
| macOS           | 14.8.5 (build 23J423)       |
| Python          | 3.11.18 (arm64, CPython)    |
| MLX             | 0.32.5                      |
| MLX-LM          | 0.32.2                      |
| Model           | Qwen3-4B                    |
| Quantisation    | 4-bit (group size 64)       |
| Repository      | mlx-community/Qwen3-4B-4bit |
| Model revision  | 4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25 |
| Model disk size | 2.1 GB (model.safetensors: 2,263,022,529 bytes) |

Model revision was read from the local Hugging Face download metadata in `models/qwen3-4b-4bit/.cache/huggingface/download/*.metadata`. The machine has no other accelerator than the M1 GPU (Metal via MLX).

## Benchmark configuration

- Temperature: 0
- Maximum generated tokens: 256
- Thinking mode: disabled via /no_think
- Execution: local
- Number of runs: 3
- No retrieval
- No fine-tuning
- No career evidence supplied

All benchmark arguments (`--model`, `--prompt`, `--max-tokens`, `--temp`) are supported by the installed MLX-LM 0.32.2 and were used exactly as specified; no adjustments were necessary. Each run used a fresh process and runs were executed sequentially.

### Benchmark prompt

Explain the difference between training and inference in three sentences. /no_think

### Exact benchmark command

```bash
time uv run --offline mlx_lm.generate \
  --model models/qwen3-4b-4bit \
  --prompt "Explain the difference between training and inference in three sentences. /no_think" \
  --max-tokens 256 \
  --temp 0
```

## Results

All results below are measured, not estimated. Token counts, throughput and peak memory are reported by MLX-LM; total runtime is the `time` wall-clock total including process start-up and model load.

| Metric                | Run 1 | Run 2 | Run 3 | Median |
| --------------------- | ----- | ----- | ----- | ------ |
| Input tokens          | 24    | 24    | 24    | 24     |
| Output tokens         | 91    | 91    | 91    | 91     |
| Prompt tokens/sec     | 50.08 | 56.91 | 55.26 | 55.26  |
| Generation tokens/sec | 20.34 | 20.97 | 22.22 | 20.97  |
| Peak memory (GB)      | 2.431 | 2.431 | 2.431 | 2.431  |
| Total runtime (s)     | 8.738 | 7.371 | 7.120 | 7.371  |

All three runs produced byte-identical output at temperature 0. Every response was coherent and addressed the question, but all three produced four sentences rather than the requested three — the content of the fourth sentence ("The main difference is that...") is a summary, so the answer is still on topic but the sentence-count instruction was not strictly followed.

## Application smoke test

Tested via the `LocalModel` wrapper in `src/careerlens/inference.py` using the same benchmark prompt, `max_tokens=256`, `temperature=0.0`, with thinking mode disabled through the wrapper's existing chat-template configuration (`enable_thinking=False`). Elapsed times measured with `time.perf_counter()` in a fresh Python process.

- Model initialisation time: 1.401 s
- Response time: 3.998 s (benchmark prompt), 1.587 s (second prompt, model already loaded)
- Response coherent: yes (both prompts)
- Follows requested output format: partially — same four-sentence deviation as the CLI runs; response also contained a minor grammatical glitch ("teach a model learn patterns") but remained understandable
- Model reuse without reload: confirmed — a second prompt on the same `LocalModel` instance responded in 1.587 s with no re-initialisation (initialisation alone takes ~1.4 s)
- Offline inference successful: yes (see below)

## Offline verification

The smoke test was repeated with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `uv run --offline`. The model directory `models/qwen3-4b-4bit` is a fully self-contained local snapshot, and `LocalModel` loads it by local path only; the run completed successfully with identical deterministic output at temperature 0.

- Model initialisation time (offline): 1.331 s
- Response time (offline): 3.851 s (benchmark prompt), 4.866 s (second prompt)
- Response coherent (offline): yes
- Offline inference successful: yes

Limitation: this verifies library-level offline mode (Hugging Face Hub and Transformers offline flags plus uv offline resolution) and that the model is loaded exclusively from the existing local model directory. It is not a genuine network-disconnection test: verifying true network isolation would require disabling network access, which would need user intervention and system changes outside this task's scope. No network settings were modified. No external API calls or model downloads occurred during any part of this baseline.

## Observations

- Peak memory was identical (2.431 GB) across all runs and comfortably within 16 GB unified memory; no memory pressure or swapping was observed.
- Run 1 was slower than runs 2–3 (8.7 s vs ~7.2–7.4 s wall clock; 50.1 vs 55–57 prompt tokens/sec), consistent with first-run warm-up (shader/kernel compilation and cache effects). The result was kept, not discarded.
- Throughput was stable after warm-up: ~20–22 generation tokens/sec, ~55 prompt tokens/sec.
- The CLI runs emitted an empty `<think>` block despite the `/no_think` instruction, while the wrapper (which disables thinking via the chat template) produced clean output. Output text differed slightly between the two paths, and the wrapper's response contained a minor grammatical glitch, presumably due to the different prompt formatting; both were coherent.
- Generation time variance was wider in the application smoke test (1.6–4.9 s for the second prompt across runs), likely background system load; no attempt was made to control for it.
- The four-sentence deviation from the "three sentences" instruction was consistent across all runs and both code paths, so it reflects the model's behaviour at temperature 0, not measurement noise.

## What the results indicate

On this hardware, the 4-bit Qwen3-4B model runs comfortably in 16 GB unified memory (~2.4 GB peak) and generates at roughly 20–22 tokens/sec, which makes interactive local inference practical for short prompts of this kind: answers of a few sentences arrive in a few seconds, and repeated prompts on a warm model are faster still. The measured figures are specific to short synthetic prompts and this model configuration.

## Limitations

This benchmark measures basic inference performance on a short synthetic prompt. It does not establish competency assessment accuracy, long-context performance or fine-tuning feasibility.

A domain-specific evaluation baseline will be established separately.
