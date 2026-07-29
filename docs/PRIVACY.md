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

Version 0.4.1 never uploads automatically. A contributor must explicitly submit a normalized result or open a pull request. Automatic opt-in submission can be added later only after its server and client code are public and documented.
