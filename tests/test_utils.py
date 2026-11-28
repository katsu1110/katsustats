"""Tests for katsustats.utils conversion helpers."""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from katsustats.utils import to_returns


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
