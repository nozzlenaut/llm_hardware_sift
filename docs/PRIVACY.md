# Privacy

LLM Hardware Sift is designed so the benchmark can be audited before it is run.

## Included in a shareable result

- CPU name
- GPU or accelerator name reported by the operating system
- total installed RAM
- operating system and architecture
- exact model filename, byte size, source, revision, quantization, and SHA-256
- llama.cpp build information
- benchmark settings
- prompt-processing and generation measurements
- number of GPU-offloaded layers reported by llama-bench
- optional notes deliberately entered by the contributor

## Not collected

- Windows, macOS, or Linux username
- computer or host name
- email address
- IP address as a stored result field
- disk serial numbers
- device serial numbers
- MAC addresses
- full local model paths
- unrelated files or directories
- user prompts or conversations

`llama-bench` generates synthetic token workloads for these tests. It does not read a contributor's chats.

## Local raw diagnostics

Raw stdout and stderr are stored under `results/raw/`. They are useful for troubleshooting and are ignored by Git. The normalized result replaces the full model path with a filename placeholder.

## Upload behavior

Version 0.5.0-alpha.2 never uploads automatically. The GUI previews and scans
normalized JSON, copies only reviewed result and failure records into a clean
submission folder, and opens the public GitHub issue form. The contributor must
still drag the JSON files into GitHub and select Submit.

After submission, a repository workflow validates only GitHub-hosted JSON
attachments. Valid records are proposed through a draft pull request so the
public data and generated comparison-table change can be reviewed before
merging. The workflow does not read or upload anything else from the
contributor's computer.
