# LLM Hardware Sift

LLM Hardware Sift is an open-source benchmark dataset for comparing how different computers run the **same exact local LLM model files under the same settings**.

Its main purpose is hardware-upgrade comparison:

> Benchmark the machine you have, then compare it with the hardware you are considering.

## Comparison dataset

Median text-generation speed (`tg128`) from the exact same Qwen3 Q4_K_M
ladder and `standard-v1` profile. Matching hardware runs are grouped and the
median is shown; `n` is the number of accepted results for that model.

<!-- BEGIN GENERATED RESULTS TABLE -->
| Model | RTX 3060 12 GB (CUDA) | ROG Ally Z1 Extreme (Vulkan) | MacBook Air M2 8 GB (Metal) | Raspberry Pi 5 8 GB (CPU) |
|---|---:|---:|---:|---:|
| 0.6B | 327.10 tok/s | 160.97 tok/s · n=2 | 48.80 tok/s | 25.47 tok/s |
| 1.7B | 198.31 tok/s | 68.48 tok/s · n=2 | 22.43 tok/s | 9.46 tok/s |
| 4B | 97.58 tok/s | 30.32 tok/s · n=2 | 10.20 tok/s | 3.72 tok/s |
| 8B | 61.70 tok/s | 16.49 tok/s · n=2 | Standard benchmark failed | System reboot during benchmark |
| 14B | 35.50 tok/s | 9.40 tok/s · n=2 | Not reached | Not reached |
| 32B | 2.40 tok/s | Out of device memory | Not reached | Not reached |
<!-- END GENERATED RESULTS TABLE -->

The v0.4.4 internal validation summary is retained as the starting dataset.
Reviewed normalized submissions are stored separately and never overwrite an
earlier run. The first GUI Ally submission is grouped with the original Ally
validation run to show repeatability rather than replacing it.

The project does **not** create an overall score or decide whether a result is good. It records the raw measurements so people can sort, filter, and compare by what matters to them.

## Why this exists

Local LLM hardware discussions often reduce complicated comparisons to statements such as “that machine is slow” or “anything under 50 tokens per second is unusable.” Those claims may use different models, quantizations, backends, contexts, and expectations.

LLM Hardware Sift uses:

- the same hash-pinned GGUF files
- the same quantization
- the same ordered model ladder
- the same llama-bench profile
- the same repetitions and aggregation
- detailed hardware and runtime metadata

That makes it possible to see both **how much faster an upgrade is** and **which larger model tiers it unlocks**.

## Built for more than single-GPU systems

**LLM Hardware Sift is designed to compare the full range of hardware people actually use for local LLMs.**

That includes discrete GPUs, integrated AMD APUs, Apple Silicon, CPU-only machines, handheld PCs, multi-GPU systems, and dedicated AI appliances. On integrated systems, the exact APU or chip is a primary field—not a generic label such as “AMD Radeon Graphics.”

## Current status: v0.5.0-alpha.2 GUI test build

Version 0.5.0-alpha.2 includes the first single-window benchmark application,
the initial ROG Ally usability fixes, and an optional high-memory extension
while retaining the command-line runner. The GUI includes:

- friendly hardware, installed-memory, usable-memory, and accelerator status
- automatic backend recommendation, installation, and validation
- the complete model ladder with descriptions, quantization, and download sizes
- overall and per-model progress plus a live diagnostic pane
- clean **Stop after this model** and **Cancel now** controls
- resumable partial downloads and suite checkpoints
- clear completion, capacity-boundary, failure, and cancellation states
- local result access and a privacy-review-first GitHub submission helper

The benchmark core supports Windows, Apple Silicon macOS, and Linux
x86_64/ARM64, including Raspberry Pi hardware detection:

- downloads official llama.cpp CPU/Vulkan archives on Linux x86_64 and ARM64
- falls back to a native Linux source build when a prebuilt is incompatible
- records Raspberry Pi model, Broadcom chipset, Cortex CPU, VideoCore GPU, RAM, and OS
- records Windows manufacturer/model and friendly CPU names through CIM
- retains native Apple Silicon Metal setup and Rosetta rejection
- validates the configured accelerator so a GPU run cannot silently become CPU-only
- keeps the exact same standardized model ladder and default benchmark profile everywhere

The runner downloads one model at a time, verifies its byte size and SHA-256 hash, benchmarks it, saves a readable JSON result, and deletes the model by default before moving upward.

**Nothing is uploaded automatically.** Results remain local unless the user
reviews the normalized JSON and explicitly submits it through GitHub.

## First run on Apple Silicon Mac

Requires a native ARM64 Python 3.10 or newer. In Terminal:

```bash
cd ~/Projects/llm-hardware-sift
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -e ".[dev]"
./.venv/bin/python -m pytest
./.venv/bin/python -m app.runner setup-llama --backend metal
./.venv/bin/python -m app.runner doctor
./.venv/bin/python -m app.runner benchmark-suite
```

Or run the readable setup helper:

```bash
./scripts/setup-macos.sh
```

`doctor` should list the Apple chip/Metal device before any model downloads begin.

## First run on Windows

For the first ROG Ally GUI test:

1. Extract the project to a normal folder such as `C:\LLM-Hardware-Sift`.
2. Double-click **Start LLM Hardware Sift.cmd**.
3. The launcher creates a private Python environment and installs dependencies
   on the first run, then opens the GUI.
4. Leave the Ally on the recommended Vulkan backend and select **Start
   benchmark**.

Python 3.10 or newer is required for this source-based alpha launcher. See the
[full Ally validation checklist](docs/ALLY_TEST.md).

For a manual development install, PowerShell activation is optional. Calling
the virtual environment's Python directly avoids execution-policy problems:

```powershell
cd C:\Projects\llm-hardware-sift
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

Install the appropriate official llama.cpp backend:

```powershell
# AMD/Intel integrated graphics
.\.venv\Scripts\python.exe -m app.runner setup-llama --backend vulkan

# NVIDIA CUDA 12 system
.\.venv\Scripts\python.exe -m app.runner setup-llama --backend cuda12
```

Then:

```powershell
.\.venv\Scripts\python.exe -m app.runner doctor
.\.venv\Scripts\python.exe -m app.runner benchmark-suite
```

## Ordered model ladder

The default, directly comparable Qwen3 ladder is:

1. Qwen3 0.6B Q4_K_M
2. Qwen3 1.7B Q4_K_M
3. Qwen3 4B Q4_K_M
4. Qwen3 8B Q4_K_M
5. Qwen3 14B Q4_K_M
6. Qwen3 32B Q4_K_M

An optional **Homelab · 72B** tier uses the exact Qwen2.5 72B Instruct
Q4_K_M file (44.16 GiB). It is visible in the GUI but remains outside the
default range, which still ends at 32B. Selecting it shows a warning before
anything is downloaded.

This extension is intended for high-memory systems such as unified-memory Macs,
128 GB Strix Halo machines, and larger CPU or multi-GPU homelabs. It answers
whether the machine can load and run one large dense model. Because Qwen3 dense
has no 72B release, the extension changes to Qwen2.5 and must not be treated as
a perfectly continuous Qwen3 performance curve. It also does not prove that
multiple models can run concurrently; that needs a separate concurrency
profile.

The behavior is intentionally sequential:

```text
download the smallest exact file
→ verify SHA-256
→ benchmark
→ save result
→ delete the model by default
→ download the next size
```

Interrupted `.part` files remain so a later run can resume. The GUI also writes
a suite checkpoint after every attempt. Keep verified models for GPU swaps or
repeat tests with:

```text
llm-sift benchmark-suite --keep-models
```

Start or stop at a selected tier:

```text
llm-sift benchmark-suite --start-at qwen3-14b-q4km
llm-sift benchmark-suite --max-model qwen3-8b-q4km
llm-sift benchmark-suite --start-at qwen2.5-72b-instruct-q4km-homelab
```

## Standard benchmark profile

`standard-v1` runs:

- prompt processing: 128 and 2,048 tokens
- text generation: 128 and 512 tokens
- three repetitions
- median summary values
- 4,096-token fit context
- batch 2,048; micro-batch 512
- automatic flash attention
- automatic layer fitting with a 1,024 MiB free-device-memory target

The headline values are median `pp2048` and median `tg128`. Individual samples remain in the result JSON.

## Transparency and privacy

- No hidden telemetry.
- No automatic upload.
- No usernames, computer names, serial numbers, MAC addresses, or full local paths in shareable results.
- Model files are never committed to the repository.
- Exact model sources and hashes live in readable JSON manifests.
- Benchmark commands, parsing, validation, and aggregation remain public and auditable.

New GitHub result-submission issues are checked against the pinned model hashes
and `standard-v1` settings. Valid records are stored on a new branch, the table
is regenerated, and a draft pull request is opened for maintainer review. The
automation never silently merges a public submission.

See [Privacy](docs/PRIVACY.md), [Methodology](docs/METHODOLOGY.md), [Roadmap](ROADMAP.md), and [Contributing](CONTRIBUTING.md).

## Repository layout

```text
app/                    runner, downloader, parser, API, schemas
benchmark_profiles/     locked test settings
model_ladders/          exact model files, order, sizes, hashes
data/                   accepted results and retained validation summary
models/                 temporary downloads; ignored by Git
results/                local results; ignored by Git
scripts/                readable setup helpers
tools/                  downloaded llama.cpp builds; ignored by Git
docs/                   methodology and privacy documentation
tests/                  offline tests
```

## License

The project code is MIT licensed. Downloaded model files are not part of this repository and remain under the license declared by their source repository.

## Linux and Raspberry Pi

Linux x86_64 and ARM64 are supported with official llama.cpp CPU and Vulkan archives.
For a Raspberry Pi comparison, use a 64-bit OS and the CPU backend:

```bash
sudo apt update
sudo apt install -y python3-venv
chmod +x scripts/setup-linux.sh
./scripts/setup-linux.sh
./.venv/bin/python -m app.runner benchmark-suite
```

The runner records Raspberry Pi model, Broadcom chipset, Cortex CPU, VideoCore GPU,
usable RAM, operating system, and ARM64 architecture when those fields are exposed by
Linux. Start with the CPU backend for a dependable baseline. Vulkan can be tested as an
additional result, with the backend kept visible so CPU and Vulkan runs are never merged.
