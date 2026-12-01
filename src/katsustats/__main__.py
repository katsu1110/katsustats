"""CLI entry point: ``katsustats report <file> [options]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from katsustats import plots, reports
from katsustats._constants import COL_DATE, COL_RETURNS


def _load(path: str, date_col: str, returns_col: str) -> pl.DataFrame:
    p = Path(path)
    if not p.exists():
        sys.exit(f"{p}: file not found.")

    suffix = p.suffix.lower()
    if suffix not in (".csv", ".parquet"):
        label = f"'{suffix}'" if suffix else "no extension"
        sys.exit(f"{p}: {label} is not supported. Use .csv or .parquet.")

    try:
        if suffix == ".parquet":
            df = pl.read_parquet(p)
        elif suffix == ".csv":
            df = pl.read_csv(p, try_parse_dates=True)
    except (OSError, pl.exceptions.PolarsError) as e:
        sys.exit(f"{p}: Failed to parse file. Error: {e}")

    missing = [c for c in [date_col, returns_col] if c not in df.columns]
    if missing:
        sys.exit(
            f"{p}: column(s) {missing} not found. "
            f"Available columns: {df.columns}. "
            f"Use --date-col / --returns-col to specify the correct names."
        )

    if df.height == 0:
        sys.exit(f"{p}: file has no data rows.")

    rename: dict[str, str] = {}
    if date_col != COL_DATE:
        rename[date_col] = COL_DATE
    if returns_col != COL_RETURNS:
        rename[returns_col] = COL_RETURNS
    if rename:
        df = df.rename(rename)

    return df


def _cmd_report(args: argparse.Namespace) -> None:
    df = _load(args.file, args.date_col, args.returns_col)

    benchmark = None
    if args.benchmark:
        benchmark = _load(
            args.benchmark,
            args.benchmark_date_col,
            args.benchmark_returns_col,
        )

    _format_fn = {
        "html": reports.html,
        "json": reports.json,
        "markdown": reports.markdown,
    }
    _format_suffix = {"html": ".html", "json": ".json", "markdown": ".md"}
    output = args.output or str(
        Path(args.file).with_suffix(_format_suffix[args.format])
    )
    _format_fn[args.format](
        df,
        benchmark=benchmark,
        rf=args.rf,
        periods=args.periods,
        title=args.title,
        output=output,
        monte_carlo=args.monte_carlo,
        mc_sims=args.mc_sims,
        mc_bust=args.mc_bust,
        mc_goal=args.mc_goal,
        mc_seed=args.mc_seed,
        mc_method=args.mc_method,
    )
    print(f"Report written to {output}")


def _cmd_snapshot(args: argparse.Namespace) -> None:
    df = _load(args.file, args.date_col, args.returns_col)
    try:
        fig = plots.plot_snapshot(
            df, window=args.window, title=args.title, theme=args.theme
        )
    except ValueError as exc:
        sys.exit(str(exc))

    output = args.output or str(
        Path(args.file).parent / (Path(args.file).stem + "_snapshot.png")
    )
    fig.savefig(
        output,
        dpi=150,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )
    plt.close(fig)
    print(f"Snapshot written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="katsustats",
        description="Generate backtest tearsheet reports from return series files.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    p_report = sub.add_parser(
        "report",
        help="Generate an HTML, JSON, or Markdown backtest report from a CSV or Parquet file.",
    )
    p_report.add_argument("file", help="Path to a .csv or .parquet returns file.")
    p_report.add_argument(
        "--title", default="Strategy", help="Report title (default: Strategy)."
    )
    p_report.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output file path (default: <file>.html, <file>.json, or <file>.md).",
    )
    p_report.add_argument(
        "--format",
        choices=["html", "json", "markdown"],
        default="html",
        help="Output report format (default: html).",
    )
    p_report.add_argument(
        "--date-col",
        default=COL_DATE,
        dest="date_col",
        help="Name of the date column (default: date).",
    )
    p_report.add_argument(
        "--returns-col",
        default=COL_RETURNS,
        dest="returns_col",
        help="Name of the returns column (default: returns).",
    )
    p_report.add_argument(
        "--rf",
        type=float,
        default=0.0,
        help="Annualized risk-free rate (default: 0.0).",
    )
    p_report.add_argument(
        "--periods",
        type=int,
        default=252,
        help="Trading days per year (default: 252). Use 365 for crypto.",
    )
    p_report.add_argument(
        "--benchmark",
        default=None,
        help="Path to a benchmark .csv or .parquet file.",
    )
    p_report.add_argument(
        "--benchmark-date-col",
        default=COL_DATE,
        dest="benchmark_date_col",
        help="Benchmark date column name (default: date).",
    )
    p_report.add_argument(
        "--benchmark-returns-col",
        default=COL_RETURNS,
        dest="benchmark_returns_col",
        help="Benchmark returns column name (default: returns).",
    )
    p_report.add_argument(
        "--monte-carlo",
        action="store_true",
        default=False,
        dest="monte_carlo",
        help="Include Monte Carlo simulation section (default: off).",
    )
    p_report.add_argument(
        "--mc-sims",
        type=int,
        default=1000,
        dest="mc_sims",
        help="Number of Monte Carlo simulations (default: 1000).",
    )
    p_report.add_argument(
        "--mc-seed",
        type=int,
        default=None,
        dest="mc_seed",
        help="Random seed for Monte Carlo reproducibility (default: None).",
    )
    p_report.add_argument(
        "--mc-bust",
        type=float,
        default=None,
        dest="mc_bust",
        help="Drawdown threshold for bust probability, e.g. -0.2 (default: None).",
    )
    p_report.add_argument(
        "--mc-goal",
        type=float,
        default=None,
        dest="mc_goal",
        help="Return threshold for goal probability, e.g. 0.5 (default: None).",
    )
    p_report.add_argument(
        "--mc-method",
        choices=["bootstrap", "shuffle"],
        default="bootstrap",
        dest="mc_method",
        help="Monte Carlo resampling method (default: bootstrap).",
    )
    p_report.set_defaults(func=_cmd_report)

    p_snap = sub.add_parser(
        "snapshot",
        help="Save a compact performance card as a PNG image.",
    )
    p_snap.add_argument("file", help="Path to a .csv or .parquet returns file.")
    p_snap.add_argument(
        "--window",
        default="1W",
        help='Lookback window: "1W", "2W", "1M", "3M", or an integer (default: 1W).',
    )
    p_snap.add_argument(
        "--title", default="Strategy", help="Card title (default: Strategy)."
    )
    p_snap.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output PNG path (default: <file>_snapshot.png).",
    )
    p_snap.add_argument(
        "--date-col",
        default=COL_DATE,
        dest="date_col",
        help="Name of the date column (default: date).",
    )
    p_snap.add_argument(
        "--returns-col",
        default=COL_RETURNS,
        dest="returns_col",
        help="Name of the returns column (default: returns).",
    )
    p_snap.add_argument(
        "--theme",
        choices=["light", "dark"],
        default="light",
        help="Theme for the snapshot (default: light).",
    )
    p_snap.set_defaults(func=_cmd_snapshot)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
