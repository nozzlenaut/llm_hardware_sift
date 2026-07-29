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

Generated files under `results/` remain local unless a contributor explicitly
reviews and attaches normalized JSON to the **Test result submission** issue
form. Raw diagnostic files are never accepted.

For a valid standardized submission, GitHub checks the privacy rules, pinned
model hash, model size, quantization, profile, and headline settings. Accepted
records are copied into `data/results/` or `data/failures/`, the README table is
regenerated, and a draft pull request is opened for maintainer review. Nothing
is merged automatically.

Maintainers can also import already-reviewed files locally:

```text
llm-sift-import-results path/to/result-1.json path/to/result-2.json
```

The importer is idempotent: the same result ID and contents are ignored on a
second pass, while conflicting contents are rejected.
