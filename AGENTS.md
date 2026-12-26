# AGENTS.md

Instructions and context for AI agents working on the `katsustats` repository.

## Context & Resources
- **Project Name**: katsustats
- **Description**: A Python library and CLI for generating financial backtest reports (HTML, JSON, Markdown). Takes a Polars DataFrame with `["date", "returns"]` columns (or pandas) and produces summary metrics, drawdown analysis, matplotlib charts, and self-contained reports.
- **Core Files**:
  - `README.md`: Overview and quickstart for humans.
  - `docs/`: Feature docs (`reports.md`, `metrics.md`, `monte-carlo.md`, `snapshot.md`, `cli.md`, `data-format.md`).
  - `examples/`: Runnable usage (`quickstart.py`, `with_benchmark.py`, `html_report.py`).
  - `CONTRIBUTING.md`: Contribution guidelines.
  - `CHANGELOG.md`: Keep a Changelog format; the `publish` skill turns `[Unreleased]` into the release section.

## Core Principles & Architecture
- **Functional Design**: Pure functions in `src/katsustats/`; no classes except small typing helpers (the `DataFrameLike` protocol, the `PeriodLabel` enum), no global state, no side effects.
- **Data Normalization**: All public functions expect `date` and `returns` columns. Use `src/katsustats/_dataframe.py:ensure_polars()` for varied inputs (pandas DataFrames, pandas Series with DatetimeIndex, Polars). Exception: `utils.to_returns()` takes price frames (no `returns` col) and converts without `ensure_polars()`.
- **Modules**:
  - `stats.py`: Pure metric computation (70+ functions: Sharpe, CAGR, drawdowns, rolling metrics, Monte Carlo, quantstats-parity extras).
  - `plots.py`: Matplotlib chart generation (21 `plot_*` functions); styling centralized via `_COLORS`, `_apply_style()`, `_add_title()`.
  - `reports.py`: Orchestration — `full()` (dict + figures), `basic()` (slim variant), `metrics(mode="basic"|"full")` (table only), `html()` / `json()` / `markdown()` (self-contained outputs).
  - `utils.py`: Prices/returns/log-returns conversions, period aggregation, monthly pivot, `download_returns()` (requires optional yfinance).
  - `_constants.py`: Column-name constants (`COL_DATE`, `COL_RETURNS`) shared across modules.
  - `__main__.py`: CLI entry point (`katsustats report` with `--format html|json|markdown`, plus `katsustats snapshot`); reads CSV/Parquet.

## Setup & Build
```bash
uv sync --dev   # includes pytest + ruff (+ pandas for input normalization)
uv build
```
- Python 3.13 (`.python-version`), requires >=3.9
- Build backend: hatchling (src layout)
- Dependencies: polars, numpy, matplotlib
- Dev dependencies: pytest, ruff, pandas, pre-commit
- Optional: yfinance (only for `utils.download_returns()`)

## CI
`.github/workflows/ci.yml` (tests, ruff) and `codeql.yml` run on every PR and push to main. All tests and ruff checks must pass before merging. `publish.yml` (PyPI) and `release-binaries.yml` (standalone CLI binaries) run when a GitHub release is published.

## Common Agent Tasks
- **Testing**: Run `uv run pytest tests/ -v`.
- **Linting**: Run `uv run ruff check src/ tests/ examples/`.
- **Formatting**: Run `uv run ruff format src/ tests/ examples/` (CI uses `--check`).
- **Adding Metrics**: Implement in `stats.py`, then register it. `summary_metrics_raw()`, JSON and Markdown follow the specs; HTML needs the extra step in `reports.py`.
  - *Summary metric*: add the key to `_summary_metric_values()` and a `(label, key, format)` row to `_SUMMARY_METRIC_SPECS` in `stats.py`. In `reports.py`, add the label to `_METRIC_GROUPS` (HTML silently drops a metric that is in no group) and its tooltip to `_METRIC_DESCRIPTIONS`.
  - *Benchmark metric*: use `_comparison_metric_values()` and `_COMPARISON_METRIC_SPECS` instead, and add the key to `_COMPARISON_KEYS` in `reports.py`, or JSON/Markdown list it as a strategy metric. The `_METRIC_GROUPS` step applies here too.
  - *Table-only metric*: `_FULL_EXTRA_METRICS` plus the `extra_raw` dict in `reports.metrics()`. These appear only in `reports.metrics(mode="full")`, not in JSON/Markdown/HTML.
- **Adding Plots**: Implement in `plots.py` using `_apply_style()`; wire it into `reports.full()` with `_handle_fig(...)` and into `_build_html()` with `_fig_to_base64(...)`.
- **Changing public behaviour**: Add an entry under `[Unreleased]` in `CHANGELOG.md` in the same change.
- **CLI sanity check**: `uv run katsustats report --help`.

## Code Conventions
- `from __future__ import annotations` in all modules; `py.typed` marker for PEP 561
- snake_case functions, `_` prefix for private helpers; short docstrings on all public functions
- Section separators: `# ---...---` comment banners
- Validate inputs explicitly with `raise ValueError` in library code (asserts are stripped under `python -O`); `sys.exit()` with user-facing messages in the CLI
- Empty input: summary metrics return NaN (not `inf`, `0.0` or an exception); report functions raise `ValueError`
- Callers may pass unsorted rows. `ensure_polars()` returns them in date order, so call it before any order-dependent step (compounding, drawdown, rolling); sort explicitly where it isn't used (`utils.to_returns()`) or after a join or group-by
- Ruff: line-length=88, target py39, select E/W/F/I/UP, ignore E501

## Agent Skills
Skills are located in `.claude/skills/`:
- `publish/SKILL.md` — Publish a new katsustats release to PyPI.
