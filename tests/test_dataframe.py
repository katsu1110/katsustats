"""Tests for input DataFrame normalization."""

from __future__ import annotations

import datetime

import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from katsustats import stats
from katsustats._dataframe import ensure_polars


def test_ensure_polars_with_polars_df(sample_df: pl.DataFrame) -> None:
    result = ensure_polars(sample_df)
    assert_frame_equal(result, sample_df)


def test_ensure_polars_with_pandas_df(
    sample_pandas_df: pd.DataFrame, sample_df: pl.DataFrame
) -> None:
    result = ensure_polars(sample_pandas_df)
    assert_frame_equal(result, sample_df)


def test_ensure_polars_with_pandas_df_indexed(
    sample_pandas_df_indexed: pd.DataFrame, sample_df: pl.DataFrame
) -> None:
    result = ensure_polars(sample_pandas_df_indexed)
    assert_frame_equal(result, sample_df)


def test_ensure_polars_with_pandas_series(
    sample_pandas_series: pd.Series, sample_df: pl.DataFrame
) -> None:
    result = ensure_polars(sample_pandas_series)
    assert_frame_equal(result, sample_df)


def test_ensure_polars_invalid_type() -> None:
    with pytest.raises(
        TypeError,
        match="df must be a Polars DataFrame, pandas DataFrame, or pandas Series, got list",
    ):
        ensure_polars([])  # type: ignore


def test_ensure_polars_missing_columns() -> None:
    df = pd.DataFrame({"price": [1, 2]})
    with pytest.raises(ValueError, match="df is missing columns"):
        ensure_polars(df)


def test_ensure_polars_invalid_pandas_type() -> None:
    idx = pd.Index([1, 2, 3])
    with pytest.raises(
        TypeError,
        match="df must be a Polars DataFrame, pandas DataFrame, or pandas Series, got Index",
    ):
        ensure_polars(idx)


def test_ensure_polars_duplicate_dates() -> None:
    df = pl.DataFrame(
        {
            "date": [
                datetime.date(2023, 1, 2),
                datetime.date(2023, 1, 2),
                datetime.date(2023, 1, 3),
            ],
            "returns": [0.1, 0.2, 0.05],
        }
    ).with_columns(pl.col("date").cast(pl.Date))

    with pytest.warns(UserWarning, match="df has duplicate dates"):
        result = ensure_polars(df)

    expected = pl.DataFrame(
        {
            "date": [datetime.date(2023, 1, 2), datetime.date(2023, 1, 3)],
            "returns": [(1.1 * 1.2 - 1.0), 0.05],
        }
    ).with_columns(pl.col("date").cast(pl.Date))

    assert_frame_equal(result, expected)


def test_unsorted_input_gives_the_same_drawdowns_and_streaks_as_sorted() -> None:
    dates = [datetime.date(2024, 1, d) for d in range(2, 8)]
    ordered = pl.DataFrame(
        {"date": dates, "returns": [0.1, -0.2, -0.1, 0.3, 0.05, -0.02]}
    )
    unsorted = ordered[[3, 1, 5, 0, 4, 2]]

    assert ensure_polars(unsorted).equals(ordered)
    # 0.8 * 0.9 - 1 = -0.28, reached only when the two losses are adjacent
    assert stats.max_drawdown(unsorted) == pytest.approx(-0.28)
    assert stats.consecutive_losses(unsorted) == 2
    assert stats.drawdown_details(unsorted).equals(stats.drawdown_details(ordered))
