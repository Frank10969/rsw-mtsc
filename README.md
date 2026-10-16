# rsw-mtsc

Code accompanying a Master's thesis on multivariate time series classification for resistance spot welding quality
inspection.

## Setup

```bash
uv sync --extra cu128   # without a CUDA GPU: uv sync --extra cpu
cp .env.example .env    # then fill in the paths
```

Modules run with `uv run --extra cu128 python -m <module>` (or `--extra cpu`); without the extra, `uv run` replaces the
installed torch build.

## Citation

See [CITATION.cff](CITATION.cff).
