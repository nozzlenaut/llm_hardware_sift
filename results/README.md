# Results

Benchmark output is written here locally but is ignored by Git by default.

- Successful normalized results: `results/*.json`
- Suite summaries: `results/suites/*.json`
- Failures: `results/failures/*.json`
- Raw diagnostics: `results/raw/`

Only normalized result or failure JSON should ever be submitted. Raw diagnostics can contain local paths and are for troubleshooting only.

The repository schemas are under `results/schema/`. The first public submission workflow will be tested through the GitHub issue form before any automated upload is enabled.
