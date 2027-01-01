# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- Unsorted input is put in date order before any metric or plot is computed. Previously `stats.max_drawdown`, `calmar`, `recovery_factor`, `ulcer_index`, `martin_ratio`, `consecutive_wins`, `consecutive_losses`, `drawdown_details`, `summary_metrics` and the cumulative-return and drawdown plots, when called directly, compounded in row order and returned wrong values. The report functions already sorted their input.
- `--date-col`, `--returns-col` and the `--benchmark-*-col` options work when the file also has another column named `date` or `returns` (e.g. `--returns-col net` on a file with both `returns` and `net`). This previously failed with a Polars `DuplicateError` traceback.

## [0.13.0] — 2026-12-11

### Fixed
- `utils.to_prices` compounds returns in date order. Unsorted input was previously compounded in row order and only then sorted by date, so the price path was wrong.
- `stats.sortino` returns 0.0 for a flat series (no downside and zero mean excess return) instead of `inf`, matching `sharpe` for zero volatility; `adjusted_sortino` follows. Positive excess return with no downside still returns `inf`.
- `utils.to_returns` accepts pandas prices with dates in a `DatetimeIndex` (named or unnamed, tz-aware included), as returned by yfinance; a `pd.Series` is used as the price column whatever its name. These inputs previously raised `ColumnNotFoundError` or `ValueError`.
- `utils.aggregate_returns(period="week")` buckets by ISO year-week (`%G-%V`). The previous `%Y-%W` key split a week spanning New Year into two buckets (e.g. `2021-52` and `2022-00`).
- `stats.max_drawdown` returns NaN for empty input instead of raising `TypeError`; `calmar` and `recovery_factor` follow.
- `stats.sortino`, `profit_factor`, `win_rate`, `avg_win` and `avg_loss` return NaN for empty input instead of `inf` or `0.0`, so every summary metric now reports an empty series as NaN.
- The report functions (`full`, `basic`, `metrics`, `html`, `json`, `markdown`) raise `ValueError` for empty `returns` instead of producing a report of NaN values (or, for `html`, an unrelated matplotlib error). `katsustats report` and `katsustats snapshot` exit with a clear message when the input file has no data rows.
- `stats.probabilistic_sharpe` applies the Bailey–López de Prado variance estimator to the per-period Sharpe ratio. The annualized Sharpe was previously substituted into that estimator, which pushed the reported probability toward 1 for ordinary sample sizes. `benchmark_sharpe` is still annualized, in the same units as `sharpe()`.
- `stats.expected_return` returns NaN when ending wealth is negative (a return below -100%) instead of raising `TypeError` from a complex power, which also broke `reports.metrics(mode="full")`; `cagr` already handled this case.
- `stats.rar` accepts `periods` (default 252) and `reports.metrics(mode="full")` passes it, so the RAR row no longer ignores a custom `periods` such as 365.
- `stats.treynor_ratio` returns NaN when the benchmark shares no dates with the strategy instead of raising `TypeError`, which also broke `summary_metrics_raw` and `reports` with such a benchmark.
- `stats.profit_factor` returns NaN for an all-zero series (0 profit / 0 loss) instead of `inf`, matching `gain_to_pain`. A series with profits and no losses still returns `inf`.

### Breaking changes
- **Validation errors changed type**: input validation in `ensure_polars()`,
  `reports` (`_validate_and_sort`), and `stats.regime_stats()` now raises
  `ValueError` instead of `AssertionError`; these checks also run under
  `python -O`. Catch `ValueError` where `AssertionError` was caught before.

## [0.1.0] — 2024-01-01

### Added
- `katsustats.reports.full()` — full backtest report with metrics, drawdown analysis, and 8 charts
- `katsustats.reports.html()` — self-contained HTML report with embedded charts
- `katsustats.stats` — 40+ pure metric functions (Sharpe, Sortino, CAGR, Calmar, VaR, CVaR, tail ratio, common sense ratio, risk of ruin, drawdown details, rolling metrics, alpha/beta, regime stats, and more)
- `katsustats.plots` — 11 matplotlib chart functions (cumulative returns, drawdown, monthly heatmap, yearly/end-of-year bar charts, return distribution, rolling Sharpe/volatility, day-of-week analysis, benchmark overlay)
- Benchmark support via `base_pnl` parameter — adds Alpha, Beta, Correlation, Information Ratio, Excess Return to summary table
- Pandas input support — DataFrames are converted to Polars automatically
- `py.typed` marker for PEP 561 type-checking support
- Apache-2.0 license

[Unreleased]: https://github.com/katsu1110/katsustats/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/katsu1110/katsustats/releases/tag/v0.1.0
