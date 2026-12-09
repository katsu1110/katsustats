"""Tests for katsustats.utils conversion helpers."""

from __future__ import annotations

import datetime

import pandas as pd
import polars as pl
import pytest

from katsustats.utils import aggregate_returns, to_prices, to_returns


def test_to_returns_sorts_unsorted_prices_before_differencing() -> None:
    """Returns must be computed against the previous date, not the previous row."""
    d = datetime.date
    prices = pl.DataFrame(
        {
            "date": [d(2024, 1, 3), d(2024, 1, 1), d(2024, 1, 2)],
            "close": [121.0, 100.0, 110.0],
        }
    )
    result = to_returns(prices)
    assert result["date"].to_list() == [d(2024, 1, 1), d(2024, 1, 2), d(2024, 1, 3)]
    assert result["returns"].to_list() == pytest.approx([0.0, 0.1, 0.1])


def test_to_prices_compounds_in_date_order_for_unsorted_input() -> None:
    """Prices must compound chronologically, not in row order."""
    d = datetime.date
    returns = pl.DataFrame(
        {
            "date": [d(2024, 1, 3), d(2024, 1, 1), d(2024, 1, 2)],
            "returns": [0.10, 0.0, -0.5],
        }
    )
    result = to_prices(returns, base=100.0)
    assert result["date"].to_list() == [d(2024, 1, 1), d(2024, 1, 2), d(2024, 1, 3)]
    assert result["price"].to_list() == pytest.approx([100.0, 50.0, 55.0])


# ---------------------------------------------------------------------------
# pandas inputs with dates in a DatetimeIndex
# ---------------------------------------------------------------------------

_CLOSES = [100.0, 110.0, 121.0]
_EXPECTED_DATES = [
    datetime.datetime(2024, 1, 1),
    datetime.datetime(2024, 1, 2),
    datetime.datetime(2024, 1, 3),
]


@pytest.mark.parametrize("index_name", ["date", None, "Date"])
def test_to_returns_pandas_frame_with_datetime_index(index_name: str | None) -> None:
    """A DatetimeIndex is promoted to the date column, whatever it is called."""
    idx = pd.date_range("2024-01-01", periods=3, name=index_name)
    prices = pd.DataFrame({"close": _CLOSES}, index=idx)
    result = to_returns(prices)
    assert result.columns == ["date", "returns"]
    assert result["date"].to_list() == _EXPECTED_DATES
    assert result["returns"].to_list() == pytest.approx([0.0, 0.1, 0.1])


@pytest.mark.parametrize("series_name", ["close", None, "AAPL"])
def test_to_returns_pandas_series_with_datetime_index(
    series_name: str | None,
) -> None:
    """A Series is used as the price column regardless of its name."""
    idx = pd.date_range("2024-01-01", periods=3)
    prices = pd.Series(_CLOSES, index=idx, name=series_name)
    result = to_returns(prices)
    assert result["date"].to_list() == _EXPECTED_DATES
    assert result["returns"].to_list() == pytest.approx([0.0, 0.1, 0.1])


def test_to_returns_pandas_unsorted_datetime_index() -> None:
    """An out-of-order DatetimeIndex is sorted before differencing."""
    idx = pd.DatetimeIndex(["2024-01-03", "2024-01-01", "2024-01-02"])
    prices = pd.Series([121.0, 100.0, 110.0], index=idx)
    result = to_returns(prices)
    assert result["date"].to_list() == _EXPECTED_DATES
    assert result["returns"].to_list() == pytest.approx([0.0, 0.1, 0.1])


def test_to_returns_pandas_tz_aware_datetime_index() -> None:
    """A tz-aware index (yfinance ``Ticker.history`` shape) converts cleanly."""
    idx = pd.date_range("2024-01-01", periods=3, tz="America/New_York", name="Date")
    prices = pd.DataFrame({"Close": _CLOSES}, index=idx)
    result = to_returns(prices, price_col="Close")
    assert result.height == 3
    assert result["returns"].to_list() == pytest.approx([0.0, 0.1, 0.1])


def test_to_returns_pandas_date_column_still_works() -> None:
    """A pandas frame with an explicit date column keeps working as before."""
    prices = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=3), "close": _CLOSES}
    )
    result = to_returns(prices)
    assert result["returns"].to_list() == pytest.approx([0.0, 0.1, 0.1])


def test_to_returns_rejects_other_pandas_objects() -> None:
    """Non-DataFrame/Series pandas objects get a clear TypeError."""
    with pytest.raises(TypeError, match="pandas DataFrame or pandas Series"):
        to_returns(pd.Index([1.0, 2.0]))


class TestAggregateReturnsWeek:
    def test_week_spanning_new_year_is_one_bucket(self):
        # Thu 2021-12-30 .. Sun 2022-01-02 is a single Mon-Sun week.
        df = pl.DataFrame(
            {
                "date": [
                    datetime.date(2021, 12, 30),
                    datetime.date(2021, 12, 31),
                    datetime.date(2022, 1, 1),
                    datetime.date(2022, 1, 3),
                ],
                "returns": [0.01, 0.02, 0.04, 0.05],
            }
        )
        out = aggregate_returns(df, "week")
        assert out.height == 2
        assert out["returns"][0] == pytest.approx(1.01 * 1.02 * 1.04 - 1)
        assert out["returns"][1] == pytest.approx(0.05)
