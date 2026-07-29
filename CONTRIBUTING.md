# Contributing

Thanks for helping make local-LLM hardware comparisons less ridiculous.

## Principles

1. Prefer readable code over clever code.
2. Keep benchmark behavior deterministic and documented.
3. Never add hidden telemetry.
4. Never silently change an existing benchmark profile.
5. Treat model hashes, raw output, and failure records as evidence.
6. Do not commit model weights, partial downloads, or private raw diagnostics.

## Development setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## Changing a benchmark profile

Do not edit a published profile in a way that changes its measurements. Create a new profile ID and explain why it exists.

## Changing a model ladder

A ladder entry must include an exact public source, revision, filename, expected byte size, SHA-256, quantization, parameter count, and license. Verify the values independently before opening a pull request.

## Public result submissions

The reviewed GitHub dataset workflow is not enabled yet. Until it is, generated files under `results/` remain local. The future public dataset will accept normalized result JSON only, never raw diagnostic files.

## Test submission workflow

The first repository test uses the **Test result submission** issue form. Attach normalized JSON only. A later release may generate pull requests or use an opt-in service, but no automatic upload is enabled in the current code.
