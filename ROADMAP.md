# Roadmap

## v0.5 — release-readiness GUI

The first GUI test build shipped in v0.5.0-alpha.1. Alpha 2 incorporates the
initial ROG Ally usability fixes and an optional 72B homelab extension. The
first Ally GUI run is imported and repeatable. The remaining work is an alpha-2
smoke test and portable packaging for public release.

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
- [x] Reviewed result importer and generated comparison table
- [x] Duplicate-machine median with per-model run count
- [x] Draft-PR automation for new GitHub submissions
- [x] Default-off 72B homelab capacity tier for 64 GB+ systems
- [x] Fresh ROG Ally validation and repeatability comparison
- [ ] Portable Windows release packaging after the Ally fixes

## First end-to-end validation

The alpha-1 GUI build ran on the ASUS ROG Ally through 14B, saved five local
results, passed privacy review, and submitted them through GitHub Issue #1.
Their median absolute difference from the earlier standardized Vulkan baseline
was 3.6%. The known 32B out-of-memory boundary remains recorded from the earlier
Ally validation; it was intentionally not downloaded again during this pass.

## Later

- Public searchable comparison site
- Multi-GPU topology and per-device offload reporting
- Dedicated appliance and CPU-only categories
- Power/energy profiles kept separate from performance-only profiles
