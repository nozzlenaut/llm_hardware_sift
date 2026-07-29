# Benchmark methodology

## Goal

Compare hardware while changing as little else as possible.

A valid standardized row is identified by the exact combination of:

- model file SHA-256
- benchmark profile
- llama.cpp build
- backend
- context and batching settings
- GPU-offload result
- hardware description

Results with different model hashes or benchmark profiles must not be silently combined.

## Model ladder

The runner processes a public JSON manifest from smallest to largest. Each entry declares the source repository, revision, filename, byte size, SHA-256, quantization, parameter count, and license.

Only one model is downloaded at a time. A verified result or failure record is saved before the runner considers the next tier.

The standard comparison ladder uses Qwen3 dense Q4_K_M files from 0.6B through
32B. The optional homelab extension uses Qwen2.5 72B Instruct Q4_K_M because
Qwen3 dense does not offer a 72B model. The exact file is 44.16 GiB and the
extension defaults off.

The 72B result is a useful single-model capacity and performance measurement for
64 GB-and-larger systems, but it is a family crossover. It must be labeled
separately and must not be interpolated as though it were the next point on the
Qwen3 performance curve.

## Measurement

`standard-v1` uses llama-bench for:

- `pp128`
- `pp2048`
- `tg128`
- `tg512`

Each case runs three times. Individual samples are retained; the median is used for comparison because it is less sensitive to a single background-process hiccup than a simple mean.

## Automatic device fitting

The profile requests automatic layer fitting rather than requiring every model to fit entirely in dedicated VRAM. This allows the same exact file to produce useful full-offload, partial-offload, or CPU-heavy results on different machines. The actual layer count and devices reported by llama-bench are saved with the result.

That distinction must remain visible on the results page. A partially offloaded result is not represented as equivalent to a full-VRAM result.

## Failures are data

A machine reaching an out-of-memory boundary is useful information. The runner records failure stage and reason, then stops before downloading larger models.

Current normalized failure reasons include:

- out of memory
- insufficient disk space
- download error
- hash mismatch
- unsupported backend
- benchmark error
- cancellation

## What this does not measure

llama-bench intentionally isolates prompt processing and token generation. It does not represent an entire chat application's time to first token, tokenization, sampling, UI latency, RAG retrieval, or agent/tool overhead. Those belong in separate future profiles rather than being mixed into this dataset.

The suite also runs one model at a time. A 128 GB machine completing the 72B
tier demonstrates that it can run that exact large model with memory headroom;
it does not measure two or more models loaded simultaneously. Concurrent serving
belongs in a future, separately labeled profile.


## macOS runtime compatibility

The runner first tests the official Apple Silicon release. If that binary targets a newer macOS than the contributor is running, the runner downloads the source for the same llama.cpp release tag and builds only `llama-bench` locally with Metal enabled. The result still records the exact llama.cpp build metadata returned by the executable.
