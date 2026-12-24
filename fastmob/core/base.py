"""`BaseDataFrame`, the parent of every fastmob dataframe wrapper, and the input handling the wrappers share."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fastmob.utils._common import _from_native

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import polars as pl
    from fastmob_vis import Chart
    from narwhals.typing import IntoDataFrame

    from fastmob.measures.evaluation.compare import ComparisonResult


def unwrap_native(value: IntoDataFrame | BaseDataFrame) -> IntoDataFrame:
    """Return the native dataframe from a Fastmob wrapper, if applicable.

    Public APIs accept native dataframe objects as well as Fastmob dataframe
    wrappers.  Keeping this conversion at the boundary lets Narwhals see the
    actual backend object without making the wrapper pretend to be a backend.

    Parameters
    ----------
    value : dataframe or BaseDataFrame
        Wrapped or unwrapped data.

    Returns
    -------
    dataframe
        ``value.df`` for a wrapper, else ``value`` itself.

    Examples
    --------
    >>> unwrap_native(BaseDataFrame([1, 2]))
    [1, 2]
    """
    return value.df if isinstance(value, BaseDataFrame) else value


def _rows_to_table(rows: Sequence[Sequence[Any]] | np.ndarray, names: Sequence[str]) -> pa.Table:
    """Build a pyarrow.Table from non-empty row-major data, one name per position in a row (extra ones are dropped)."""
    arrays = [pa.array([row[i] for row in rows]) for i in range(len(rows[0]))]
    return pa.table(dict(zip(names, arrays)))


def _require_valid_rename(mapping: Mapping[Any, str], available: Collection[Any]) -> None:
    """Raise ``ValueError`` when ``mapping`` cannot be applied to the columns (or row positions) ``available``.

    A column to rename must exist, and its new name must not be that of a column that stays.
    """
    missing = [source for source in mapping if source not in available]
    if missing:
        raise ValueError(f"Cannot rename {missing}: not among the columns {list(available)}")
    for source, target in mapping.items():
        if target in available and target not in mapping:
            raise ValueError(f"Cannot rename {source!r} to {target!r}: the data already has a column {target!r}")


def _rename_native_columns(df: IntoDataFrame, mapping: Mapping[Any, str]) -> IntoDataFrame:
    """Rename the columns of a native dataframe.

    A column to rename that ``df`` does not have, or a new name already taken, raises ``ValueError``.
    """
    mapping = {source: target for source, target in mapping.items() if source != target}
    if not mapping:
        return df
    frame = _from_native(df)
    _require_valid_rename(mapping, frame.columns)
    return frame.rename(mapping).to_native()


class BaseDataFrame:
    """A native eager dataframe in ``.df``, plus the methods every fastmob wrapper has.

    Indexing, ``len``, iteration and any attribute not defined here go straight to the native dataframe, so a
    wrapper can be used like the dataframe it holds.

    Parameters
    ----------
    df : dataframe
        The data, stored as it is.

    Examples
    --------
    >>> import pandas as pd
    >>> wrapper = BaseDataFrame(pd.DataFrame({"a": [1, 2]}))
    >>> len(wrapper), wrapper.shape, wrapper["a"].tolist()
    (2, (2, 1), [1, 2])
    """

    def __init__(self, df: IntoDataFrame) -> None:
        self.df = df

    def __contains__(self, item: object) -> bool:
        return item in self.df

    def __getitem__(self, item: Any) -> Any:
        return self.df[item]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.df[key] = value

    def __getattr__(self, name: str) -> Any:
        return getattr(self.df, name)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.df)

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return repr(self.df)

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, columns)`` of the native dataframe."""
        return self.df.shape

    @property
    def columns(self) -> Any:
        """The native dataframe's ``columns`` attribute, whose type depends on the backend."""
        return self.df.columns

    def to_native(self) -> IntoDataFrame:
        """Return the stored native dataframe (a PyArrow table for tables built by the library's own readers)."""
        return self.df

    def to_pandas(self) -> pd.DataFrame:
        """Return the wrapped data as a native pandas DataFrame."""
        return _from_native(self.df).to_pandas()

    def to_polars(self) -> pl.DataFrame:
        """Return the wrapped data as a native Polars DataFrame."""
        return _from_native(self.df).to_polars()

    def compare_to(
        self,
        other: BaseDataFrame,
        value_col: str,
        *,
        group_col: str | None = None,
        metric: Any | None = None,
    ) -> ComparisonResult:
        """Compare ``value_col`` against ``other``, optionally grouped by ``group_col``.

        See `fastmob.measures.evaluation.compare.compare_to`.

        Parameters
        ----------
        other : BaseDataFrame
            Wrapper to compare against.
        value_col : str
            Column compared, present in both.
        group_col : str, optional
            Column that defines the groups.
        metric : callable, optional
            ``(array, array) -> float``; the Wasserstein distance when None.

        Returns
        -------
        ComparisonResult
            The overall value and the per-group values.

        Examples
        --------
        >>> import pandas as pd
        >>> left = BaseDataFrame(pd.DataFrame({"minutes": [1.0, 2.0]}))
        >>> right = BaseDataFrame(pd.DataFrame({"minutes": [2.0, 3.0]}))
        >>> left.compare_to(right, "minutes").overall
        1.0
        """
        from fastmob.measures.evaluation.compare import compare_to as _compare_to

        return _compare_to(self.df, other.df, value_col, group_col=group_col, metric=metric)

    def plot_ecdf(self, value_col: str, *, second: IntoDataFrame | BaseDataFrame | None = None, **kwargs: Any) -> Chart:
        """Build an ECDF chart for an existing numeric or list-valued column.

        Requires the optional ``fastmob[vis]`` extra, as do the other ``plot_*`` methods.

        Parameters
        ----------
        value_col : str
            Column to plot.
        second : dataframe or BaseDataFrame, optional
            A second data set with the same column, drawn on the same axes.
        **kwargs
            Forwarded to `fastmob.vis.ecdf`.

        Returns
        -------
        Chart
            The chart.

        Examples
        --------
        >>> chart = jumps.plot_ecdf("jump_lengths")  # doctest: +SKIP
        """
        from fastmob.utils._common import require_optional

        vis = require_optional("fastmob.vis", "vis")
        other = getattr(second, "df", second)
        return vis.ecdf(self.df, value_col=value_col, second=other, **kwargs)

    def plot_bar(self, *, category_col: str, value_col: str, **kwargs: Any) -> Chart:
        """Build a categorical bar chart from existing columns."""
        from fastmob.utils._common import require_optional

        return require_optional("fastmob.vis", "vis").bar(
            self.df, category_col=category_col, value_col=value_col, **kwargs
        )

    def plot_heatmap(self, *, x_col: str, y_col: str, value_col: str, **kwargs: Any) -> Chart:
        """Build a long-form heatmap from existing columns."""
        from fastmob.utils._common import require_optional

        return require_optional("fastmob.vis", "vis").heatmap(
            self.df, x_col=x_col, y_col=y_col, value_col=value_col, **kwargs
        )

    def plot_scatter(self, *, x_col: str, y_col: str, **kwargs: Any) -> Chart:
        """Build a scatter chart from existing columns."""
        from fastmob.utils._common import require_optional

        return require_optional("fastmob.vis", "vis").scatter(self.df, x_col=x_col, y_col=y_col, **kwargs)

    def plot_boxplot(self, *, category_col: str, value_col: str, **kwargs: Any) -> Chart:
        """Build a box plot from existing long-form columns."""
        from fastmob.utils._common import require_optional

        return require_optional("fastmob.vis", "vis").boxplot(
            self.df, category_col=category_col, value_col=value_col, **kwargs
        )
