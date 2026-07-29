# ROG Ally first GUI validation

This checklist documents the first end-to-end release-readiness test for the
GUI build. Alpha 1 completed through 14B on July 29, 2026; 32B was intentionally
skipped because the earlier standardized run already recorded its
out-of-memory boundary.

## Fresh-run procedure

1. Download and extract the project to a normal local folder such as
   `C:\LLM-Hardware-Sift`. Do not run it from inside the ZIP.
2. Double-click `Start LLM Hardware Sift.cmd`.
3. On the first launch, a small setup window creates `.venv` and installs the
   Python dependencies. Later launches go directly to the GUI.
4. Confirm the hardware card identifies the ASUS ROG Ally, Ryzen Z1 Extreme,
   AMD Radeon graphics, approximately 16 GB installed/shared memory, and
   Windows x64.
5. Confirm the recommended backend is Vulkan.
6. Leave the model range at 0.6B through 32B and leave **Keep downloaded
   models** off.
7. Select **Start benchmark**. The app installs and validates the official
   Vulkan llama.cpp build before downloading the first model.
8. Let the suite run until it completes or reaches the hardware boundary.

## Expected baseline

The earlier command-line Ally validation produced these median `tg128`
generation speeds:

| Model | Earlier Ally Vulkan result |
|---|---:|
| 0.6B | 165.95 tok/s |
| 1.7B | 68.06 tok/s |
| 4B | 30.67 tok/s |
| 8B | 17.16 tok/s |
| 14B | 9.44 tok/s |
| 32B | Out of device memory |

Small differences are normal because of temperatures, Windows background work,
power mode, and llama.cpp release changes. Flag a result for review when a
completed tier differs by more than roughly 15%; do not delete it.

The expected 32B out-of-memory stop is a successful capacity-boundary result,
not a broken test. The app should save a normalized failure record, stop before
doing anything larger, and keep the verified 32B file for an easy retry.

## Alpha-1 repeatability result

The GUI run differed from the earlier Ally run by 3.6% on average across the
five completed tiers. Per-model differences were -6.0%, +1.2%, -2.3%, -7.8%,
and -0.8% from 0.6B through 14B. The reviewed files landed in GitHub Issue #1
and are retained separately in `data/results/`.

## Recovery checks

- During a download, select **Cancel now**, close the app, reopen it, and start
  again. The `.part` file should resume rather than restart.
- During a benchmark, select **Stop after this model**. The active model should
  finish and save before the suite stops.
- Completed result JSON should remain under `results/`; raw diagnostics should
  remain under `results/raw/`.

## Privacy and GitHub submission

1. Select **Review & submit**.
2. Read the exact normalized JSON preview.
3. Confirm the privacy checkbox.
4. Select **Prepare reviewed files**. The app copies only normalized result and
   failure JSON into a clean submission folder.
5. Select **Open GitHub form**, drag those JSON files into the issue, check
   GitHub's privacy confirmations, and submit.

Nothing is uploaded automatically. Never attach files from `results/raw/`.
