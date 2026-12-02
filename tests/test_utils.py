"""Tests for katsustats.utils conversion helpers."""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from katsustats.utils import aggregate_returns, to_returns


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
