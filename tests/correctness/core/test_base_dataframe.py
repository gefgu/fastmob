"""The behaviour every fastmob dataframe wrapper inherits from `BaseDataFrame`."""

from __future__ import annotations

import sys
from types import ModuleType

import pandas as pd
import polars as pl
import pytest
from fastmob.core.base import BaseDataFrame, _rename_native_columns, _rows_to_table


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 2], "b": [3, 4]})


def test_a_wrapper_behaves_like_the_dataframe_it_holds() -> None:
    frame = _frame()
    wrapper = BaseDataFrame(frame)

    assert "a" in wrapper and "z" not in wrapper
    assert list(wrapper) == ["a", "b"]
    assert len(wrapper) == 2
    assert repr(wrapper) == repr(frame)
    assert list(wrapper.columns) == ["a", "b"]
    assert wrapper.dtypes.tolist() == frame.dtypes.tolist()  # anything else comes from the dataframe
    assert wrapper.to_native() is frame

    wrapper["c"] = wrapper["a"] * 10

    assert frame["c"].tolist() == [10, 20]


def test_conversions_keep_the_values() -> None:
    wrapper = BaseDataFrame(pl.DataFrame({"a": [1, 2]}))

    assert isinstance(wrapper.to_pandas(), pd.DataFrame)
    assert wrapper.to_pandas()["a"].tolist() == [1, 2]
    assert isinstance(BaseDataFrame(_frame()).to_polars(), pl.DataFrame)
    assert BaseDataFrame(_frame()).to_polars()["b"].to_list() == [3, 4]


def test_rows_become_named_columns() -> None:
    table = _rows_to_table([[1, "x", 9.0], [2, "y", 8.0]], ["id", "name"])

    assert table.to_pydict() == {"id": [1, 2], "name": ["x", "y"]}


def test_renaming_a_column_to_itself_changes_nothing() -> None:
    frame = _frame()

    assert _rename_native_columns(frame, {"a": "a"}) is frame
    assert list(_rename_native_columns(frame, {"a": "z"}).columns) == ["z", "b"]
    with pytest.raises(ValueError, match="Cannot rename"):
        _rename_native_columns(frame, {"q": "z"})


@pytest.fixture()
def charts(monkeypatch) -> ModuleType:
    """A stand-in for the optional visualization package that records what it was asked to draw."""
    vis = ModuleType("fastmob.vis")
    for name in ["ecdf", "bar", "heatmap", "scatter", "boxplot"]:
        setattr(vis, name, lambda data, _name=name, **kwargs: (_name, data, kwargs))
    monkeypatch.setitem(sys.modules, "fastmob.vis", vis)
    return vis


@pytest.mark.parametrize(
    ("method", "chart", "arguments"),
    [
        ("plot_bar", "bar", {"category_col": "a", "value_col": "b"}),
        ("plot_heatmap", "heatmap", {"x_col": "a", "y_col": "b", "value_col": "a"}),
        ("plot_scatter", "scatter", {"x_col": "a", "y_col": "b"}),
        ("plot_boxplot", "boxplot", {"category_col": "a", "value_col": "b"}),
    ],
)
def test_plot_methods_draw_the_wrapped_data(charts, method, chart, arguments) -> None:
    frame = _frame()

    name, data, kwargs = getattr(BaseDataFrame(frame), method)(**arguments, title="t")

    assert name == chart and data is frame
    assert kwargs == {**arguments, "title": "t"}


def test_plot_ecdf_unwraps_the_second_data_set(charts) -> None:
    first, second = _frame(), _frame()

    name, data, kwargs = BaseDataFrame(first).plot_ecdf("a", second=BaseDataFrame(second))

    assert name == "ecdf" and data is first
    assert kwargs["second"] is second and kwargs["value_col"] == "a"
    assert BaseDataFrame(first).plot_ecdf("a")[2]["second"] is None


def test_compare_to_compares_the_two_columns() -> None:
    left = BaseDataFrame(pd.DataFrame({"g": ["x", "x", "y"], "v": [1.0, 2.0, 5.0]}))
    right = BaseDataFrame(pd.DataFrame({"g": ["x", "x", "y"], "v": [2.0, 3.0, 5.0]}))

    result = left.compare_to(right, "v", group_col="g")

    assert result.groups == [("x", 1.0), ("y", 0.0)]
    assert result.overall == 0.5  # the mean over the groups
