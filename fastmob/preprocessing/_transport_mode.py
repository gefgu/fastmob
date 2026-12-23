"""Transport-mode classification and modal-split aggregation for Triplegs.

Ported from trackintel's `predict_transport_mode`/`calculate_modal_split`
(`analysis/labelling.py`, `analysis/modal_split.py`). Operates on the small,
already-aggregated per-tripleg summary table (one row per tripleg, never per
raw GPS fix), so -- like `fastmob.preprocessing.cluster`/`stay_locations`/
`segment` before it -- these operations use Narwhals directly.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypeVar, overload

import narwhals as nw

from fastmob.constants import TEMPORAL_TRUNCATE_UNITS
from fastmob.utils._common import (
    _arrow_series,
    _as_arrow,
    _as_local_time,
    _drop_null_datetimes,
    _from_native,
    _own_data,
    _present_mask,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core import Staypoints, Triplegs

# trackintel's own default thresholds are expressed in m/s (15/3.6,
# 100/3.6); Triplegs' speed column is already km/h, so the equivalent
# thresholds are expressed directly in km/h here (15 km/h ~ upper bound of
# walking/biking, 100 km/h ~ upper bound of typical car travel).
DEFAULT_MODE_CATEGORIES: dict[float, str] = {
    15.0: "slow_mobility",
    100.0: "motorized_mobility",
    math.inf: "fast_mobility",
}

_FREQ_TRUNCATE_UNITS = {freq: unit for freq, unit in TEMPORAL_TRUNCATE_UNITS.items() if freq != "year"}

_Wrapper = TypeVar("_Wrapper", "Staypoints", "Triplegs")

_MS_PER_DAY = 86_400_000


def _frequency_bucket(column: str, freq: str) -> nw.Expr:
    """Return the start of the ``freq`` period each naive datetime of ``column`` falls in; weeks start on Monday.

    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(pd.DataFrame({"t": pd.to_datetime(["2020-01-08 15:00"])}), eager_only=True)
    >>> str(df.select(_frequency_bucket("t", "week")).to_native().iloc[0, 0])
    '2020-01-06 00:00:00'
    """
    local = nw.col(column)
    if freq != "week":
        return local.dt.truncate(_FREQ_TRUNCATE_UNITS[freq])
    # Narwhals cannot truncate to weeks. 1970-01-01 was a Thursday, three days after a Monday.
    days = local.dt.timestamp("ms") // _MS_PER_DAY
    monday = (days + 3) // 7 * 7 - 3
    return (monday * _MS_PER_DAY).cast(nw.Datetime("ms"))


@overload
def _as_native_and_wrapper(table: _Wrapper) -> tuple[IntoDataFrame, _Wrapper]: ...


@overload
def _as_native_and_wrapper(table: IntoDataFrame) -> tuple[IntoDataFrame, None]: ...


def _as_native_and_wrapper(
    table: Staypoints | Triplegs | IntoDataFrame,
) -> tuple[IntoDataFrame, Staypoints | Triplegs | None]:
    """Split a fastmob wrapper into its dataframe and itself (to rebuild the same type); None for a plain dataframe."""
    if hasattr(table, "df"):
        return table.df, table
    return table, None


@overload
def predict_transport_mode(
    triplegs: Triplegs,
    method: str = ...,
    categories: dict[float, str] | None = ...,
    *,
    speed_col: str = ...,
) -> Triplegs: ...


@overload
def predict_transport_mode(
    triplegs: IntoDataFrame,
    method: str = ...,
    categories: dict[float, str] | None = ...,
    *,
    speed_col: str = ...,
) -> IntoDataFrame: ...


def predict_transport_mode(
    triplegs: Triplegs | IntoDataFrame,
    method: str = "simple-coarse",
    categories: dict[float, str] | None = None,
    *,
    speed_col: str = "mean_speed_kmh",
) -> Triplegs | IntoDataFrame:
    """Classify each tripleg's transport mode from its average speed.

    A row gets the label of the smallest threshold that its speed does not exceed. Rows faster than every
    threshold get the label of the largest threshold. Rows with a missing speed (null or NaN) get a null label.

    Parameters
    ----------
    triplegs : Triplegs or dataframe
        A `fastmob.core.Triplegs` instance, or any Narwhals-compatible
        dataframe with a ``speed_col`` column.
    method : str, optional
        Only ``"simple-coarse"`` (speed-threshold binning) is implemented.
    categories : dict[float, str], optional
        Mapping of upper-bound speed threshold (km/h) to mode label, evaluated in ascending order (make the last
        key ``math.inf`` to say what the fastest rows are). Defaults to `DEFAULT_MODE_CATEGORIES`.
    speed_col : str, optional
        Column holding each row's average speed, km/h. Default
        ``"mean_speed_kmh"`` (Triplegs' own column).

    Returns
    -------
    Triplegs or dataframe
        Input with an added ``mode`` column, in the same type/backend as
        input.

    References
    ----------
    - Martin, F. et al. (2023) trackintel: ``predict_transport_mode``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import predict_transport_mode
    >>> legs = pd.DataFrame({"mean_speed_kmh": [5.0, 50.0, 300.0]})
    >>> predict_transport_mode(legs)["mode"].tolist()
    ['slow_mobility', 'motorized_mobility', 'fast_mobility']
    """
    if method != "simple-coarse":
        raise ValueError(f"unknown transport-mode method: {method!r}; choose from ['simple-coarse']")

    thresholds = sorted((DEFAULT_MODE_CATEGORIES if categories is None else categories).items())

    native_df, wrapper = _as_native_and_wrapper(triplegs)
    nw_df = _from_native(native_df)

    # Built from the largest threshold inwards, so the smallest matching threshold wins.
    mode_expr = None
    for threshold, label in reversed(thresholds):
        if mode_expr is None:
            mode_expr = nw.lit(label)
        else:
            mode_expr = nw.when(nw.col(speed_col) <= threshold).then(nw.lit(label)).otherwise(mode_expr)

    speed = nw_df.get_column(speed_col)
    if speed.null_count() or (speed.dtype.is_float() and speed.is_nan().any()):
        present = _present_mask(_as_arrow(speed))
        nw_df = nw_df.with_columns(_arrow_series(nw_df, "__has_speed__", present))
        nw_df = nw_df.with_columns(nw.when(nw.col("__has_speed__")).then(mode_expr).alias("mode"))
        result_native = nw_df.drop("__has_speed__").to_native()
    else:
        result_native = nw_df.with_columns(mode_expr.alias("mode")).to_native()

    result_native = _own_data(result_native, "mode")
    if wrapper is not None:
        from fastmob.core.triplegs_dataframe import Triplegs

        return Triplegs(result_native, uid_col=wrapper.uid_col, validate=False)
    return result_native


predict_transport_mode.__module__ = "fastmob.preprocessing"


def calculate_modal_split(
    triplegs: Triplegs | IntoDataFrame,
    freq: str | None = None,
    metric: str = "count",
    per_user: bool = False,
    normalize: bool = False,
) -> IntoDataFrame:
    """Aggregate a ``mode``-labeled Triplegs table into a modal-split table.

    1. Group by ``mode``, plus the user (``per_user``) and the time bucket of ``started_at`` (``freq``).
    2. Count the triplegs, or sum their length or duration.
    3. With ``normalize``, divide by the total of the same user and time bucket (or of the whole table).

    Parameters
    ----------
    triplegs : Triplegs or dataframe
        Must already have a ``mode`` column (see `predict_transport_mode`).
    freq : str, optional
        Time-bucket the split by ``started_at``: one of ``"hour"``,
        ``"day"``, ``"week"``, ``"month"``. ``None`` (default): no time
        bucketing.
    metric : str, optional
        ``"count"`` (default, number of triplegs), ``"distance"`` (sum of
        ``length_km``), or ``"duration"`` (sum of ``duration_s``).
    per_user : bool, optional
        When True, split per user as well; requires a `Triplegs` wrapper with a user column. Default False.
    normalize : bool, optional
        When True, make the values of each user and time bucket sum to 1. Default False.

    Returns
    -------
    dataframe
        One row per ``mode``, plus the user column and ``__freq_bucket__`` when requested, with a ``value``
        column.

    Raises
    ------
    ValueError
        For an unknown ``metric`` or ``freq``, a missing ``mode`` column, or ``per_user`` without a user column.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import calculate_modal_split
    >>> legs = pd.DataFrame({"mode": ["walk", "car", "car"]})
    >>> split = calculate_modal_split(legs, normalize=True).sort_values("mode")
    >>> split["value"].round(2).tolist()
    [0.67, 0.33]
    """
    if metric not in ("count", "distance", "duration"):
        raise ValueError(f"unknown modal-split metric: {metric!r}; choose from ['count', 'distance', 'duration']")
    if freq is not None and freq not in _FREQ_TRUNCATE_UNITS:
        raise ValueError(f"unknown modal-split freq: {freq!r}; choose from {sorted(_FREQ_TRUNCATE_UNITS)}")

    native_df, wrapper = _as_native_and_wrapper(triplegs)
    nw_df = _from_native(native_df)
    if "mode" not in nw_df.columns:
        raise ValueError("calculate_modal_split requires a 'mode' column; run predict_transport_mode first")

    uid_col = getattr(wrapper, "uid_col", None)
    group_cols: list[str] = ["mode"]
    if per_user:
        if uid_col is None:
            raise ValueError("per_user=True requires triplegs to have a uid column")
        group_cols = [uid_col, *group_cols]
    if freq is not None:
        nw_df = _drop_null_datetimes(nw_df, "started_at")
        nw_df = _as_local_time(nw_df, "started_at")  # periods are those of the local calendar
        nw_df = nw_df.with_columns(_frequency_bucket("started_at", freq).alias("__freq_bucket__"))
        group_cols = ["__freq_bucket__", *group_cols]

    if metric == "count":
        agg_expr = nw.len().alias("value")
    elif metric == "distance":
        agg_expr = nw.col("length_km").sum().alias("value")
    else:
        agg_expr = nw.col("duration_s").sum().alias("value")

    result = nw_df.group_by(group_cols).agg(agg_expr)

    if normalize:
        norm_group_cols = [col for col in group_cols if col != "mode"]
        if norm_group_cols:
            totals = result.group_by(norm_group_cols).agg(nw.col("value").sum().alias("__total__"))
            result = (
                result.join(totals, on=norm_group_cols, how="left")
                .with_columns((nw.col("value") / nw.col("__total__")).alias("value"))
                .drop("__total__")
            )
        else:
            total = float(result.get_column("value").to_numpy().sum())
            result = result.with_columns((nw.col("value") / total).alias("value"))

    return result.to_native()


calculate_modal_split.__module__ = "fastmob.preprocessing"
