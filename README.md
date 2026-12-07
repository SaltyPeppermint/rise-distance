# rise-distance

Exact-size term sampling and guided equality saturation over cyclic e-graphs.

See [`docs/README.md`](docs/README.md) for algorithm documentation and [`typst/main.pdf`](typst/main.pdf) for the slide deck.

## Running experiments

```bash
uv run scripts/experiment.py --language math prop   # one or more languages
```

This builds the Rust bins, generates the benchmarks (if missing), computes the baseline (if missing), and runs the guided-search grid in "benchmode". Re-running skips already-completed grid runs and resumes aborted ones in place.

## Data & analysis

See [`analysis/README.md`](analysis/README.md).
