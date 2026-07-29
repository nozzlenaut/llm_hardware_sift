# Results

Benchmark output is written here locally but is ignored by Git by default.

- Successful normalized results: `results/*.json`
- Suite summaries: `results/suites/*.json`
- Failures: `results/failures/*.json`
- Raw diagnostics: `results/raw/`

Only normalized result or failure JSON should ever be submitted. Raw diagnostics can contain local paths and are for troubleshooting only.

The repository schemas are under `results/schema/`. Reviewed submissions are
validated and copied into the public dataset under `data/results/` or
`data/failures/`; the contributor's local `results/` folder remains ignored.
