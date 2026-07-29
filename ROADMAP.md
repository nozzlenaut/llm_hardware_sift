# Roadmap

## v0.5 — release-readiness GUI

- One-window benchmark application
- Automatic Python/dependency and llama.cpp backend setup
- Friendly hardware, installed-memory, usable-memory, and accelerator detection
- Backend validation before model downloads
- Model ladder with parameter count, exact quantization, download size, and memory warning
- Overall progress and per-model progress
- Live output pane
- Stop after current model and cancel controls
- Clear success, failure, and interrupted-run recovery
- Open/export results
- Privacy preview before submission
- GitHub test submission flow

## First end-to-end validation

Run the GUI build on the ASUS ROG Ally and compare against the existing standardized Vulkan baseline. The test should verify setup, repeatability, local storage, the 32B out-of-memory boundary, privacy review, and GitHub submission.

## Later

- Public searchable comparison site
- Multi-GPU topology and per-device offload reporting
- Dedicated appliance and CPU-only categories
- Power/energy profiles kept separate from performance-only profiles
