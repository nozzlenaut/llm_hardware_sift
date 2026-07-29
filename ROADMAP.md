# Roadmap

## v0.5 — release-readiness GUI

The first GUI test build is implemented in v0.5.0-alpha.1. The remaining work
is real-hardware validation, fixes from that run, and packaging for public
release.

- [x] One-window benchmark application
- [x] Automatic Python/dependency and llama.cpp backend setup
- [x] Friendly hardware, installed-memory, usable-memory, and accelerator detection
- [x] Backend validation before model downloads
- [x] Model ladder with parameter count, exact quantization, download size, and memory warning
- [x] Overall progress and per-model progress
- [x] Live output pane
- [x] Stop after current model and cancel controls
- [x] Clear success, failure, and interrupted-run recovery
- [x] Open/export results
- [x] Privacy preview before submission
- [x] GitHub test submission flow
- [ ] Fresh ROG Ally validation and repeatability comparison
- [ ] Portable Windows release packaging after the Ally fixes

## First end-to-end validation

Run the GUI build on the ASUS ROG Ally and compare against the existing standardized Vulkan baseline. The test should verify setup, repeatability, local storage, the 32B out-of-memory boundary, privacy review, and GitHub submission.

## Later

- Public searchable comparison site
- Multi-GPU topology and per-device offload reporting
- Dedicated appliance and CPU-only categories
- Power/energy profiles kept separate from performance-only profiles
