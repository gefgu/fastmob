"""Daily home-anchored mobility motifs."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc
from narwhals.typing import IntoDataFrame

from fastmob import _core
from fastmob.constants import (
    DURATION_CANDIDATES,
    END_TIMESTAMP_CANDIDATES,
    LOCATION_CANDIDATES,
    PURPOSE_CANDIDATES,
    TIMESTAMP_CANDIDATES,
    USER_ID_CANDIDATES,
)
from fastmob.utils._common import (
    _as_arrow,
    _as_naive_microseconds,
    _detect_visit_columns,
    _drop_null_datetimes,
    _from_native,
    _joint_factorize_arrow_values,
    _parsed_datetimes,
    _pick_existing_column,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _build_user_ranges_auto, _uid_arrow

if TYPE_CHECKING:
    from fastmob.core.locations_dataframe import Locations
    from fastmob.core.staypoints_dataframe import Staypoints


class _MotifColumns(NamedTuple):
    """Names of the visit columns that `daily_motifs` reads."""

    uid: str
    location: str
    purpose: str
    start: str
    end: str
    duration: str | None


def _detect_motif_columns(
    df: nw.DataFrame,
    *,
    uid_col: str | None,
    location_col: str | None,
    purpose_col: str | None,
    datetime_col: str | None,
    end_datetime_col: str | None,
    duration_col: str | None,
) -> _MotifColumns:
    """Resolve the visit columns that are not named explicitly.

    Every column but the duration is required: the result is assembled per user, so there is no
    single-individual mode.

    Parameters
    ----------
    df : narwhals.DataFrame
        Visits.
    uid_col : str or None
        User-ID column.
    location_col : str or None
        Location-ID column.
    purpose_col : str or None
        Purpose column.
    datetime_col : str or None
        Visit start column.
    end_datetime_col : str or None
        Visit end column.
    duration_col : str or None
        Visit duration column.

    Returns
    -------
    _MotifColumns
        The resolved names; ``duration`` is None when there is no duration column.

    Raises
    ------
    ValueError
        When a required column is not found, or ``duration_col`` names a missing one.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> columns = ["uid", "location_id", "purpose", "start_timestamp", "end_timestamp"]
    >>> df = nw.from_native(pd.DataFrame(columns=columns), eager_only=True)
    >>> _detect_motif_columns(
    ...     df, uid_col=None, location_col=None, purpose_col=None,
    ...     datetime_col=None, end_datetime_col=None, duration_col=None,
    ... ).start
    'start_timestamp'
    """
    columns = df.columns
    names = _detect_visit_columns(
        columns,
        uid_col=uid_col,
        location_col=location_col,
        start_col=datetime_col,
        end_col=end_datetime_col,
        purpose_col=purpose_col,
        purpose_candidates=PURPOSE_CANDIDATES,
    )

    if names.uid is None:
        raise ValueError(f"Could not find a user-ID column; checked {USER_ID_CANDIDATES}")
    if names.location is None:
        raise ValueError(f"Could not find a location column; checked {LOCATION_CANDIDATES}")
    if names.purpose is None:
        raise ValueError(f"Could not find a purpose column; checked {PURPOSE_CANDIDATES}")
    if names.start is None:
        raise ValueError(f"Could not find a start-timestamp column; checked {TIMESTAMP_CANDIDATES}")
    if names.end is None:
        raise ValueError(f"Could not find an end-timestamp column; checked {END_TIMESTAMP_CANDIDATES}")

    if duration_col is None:
        duration_col = _pick_existing_column(columns, DURATION_CANDIDATES)
    elif duration_col not in columns:
        raise ValueError(f"Duration column {duration_col!r} does not exist.")
    return _MotifColumns(names.uid, names.location, names.purpose, names.start, names.end, duration_col)


def _encode_locations(*columns: nw.Series) -> tuple[pa.Array, ...]:
    """Turn location-id columns into ``uint32`` codes that agree across the columns.

    1. Integer ids without nulls that all fit in ``uint32`` (the usual cluster ids) are cast as they are: raw values
       already agree between tables.
    2. Otherwise (strings, nulls, negative ids, or large ids such as H3 cells) the columns are factorized with one
       codebook into dense codes, after casting them to one type if their types differ.

    Parameters
    ----------
    *columns : narwhals.Series
        Location ids, for example of the visits and of the location catalogue.

    Returns
    -------
    tuple of pyarrow.Array
        Codes, in the order the columns were given.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> series = nw.from_native(pd.Series([7, 2**40, 7]), series_only=True)
    >>> [codes.to_pylist() for codes in _encode_locations(series)]
    [[0, 1, 0]]
    """
    arrays = [_as_arrow(column) for column in columns]
    integers = all(column.dtype.is_integer() for column in columns)
    if integers and all(column.null_count() == 0 for column in columns):
        try:
            return tuple(pc.cast(array, pa.uint32()) for array in arrays)
        except pa.ArrowInvalid:
            pass  # an id outside uint32 would wrap around and collide with another one
    if len({array.type for array in arrays}) > 1:
        try:
            arrays = [pc.cast(array, pa.int64() if integers else pa.string()) for array in arrays]
        except pa.ArrowInvalid:  # an unsigned id above the int64 range
            arrays = [pc.cast(array, pa.string()) for array in arrays]
    return _joint_factorize_arrow_values(*arrays, mask_missing=False)


def _encode_purposes(purposes: nw.Series) -> tuple[pa.Array, int, int]:
    """Encode purpose strings for the motif kernels.

    1. Passes the column's own string chunks to Rust when it exports Arrow streams, else converts it.
    2. ``encode_motif_purposes`` gives each distinct purpose a code and reports the codes the
       kernels need.

    Parameters
    ----------
    purposes : narwhals.Series
        String purposes. ``"HOME"`` (exact match) marks home.

    Returns
    -------
    codes : pyarrow.Array
        ``uint16`` code of each row.
    home_code : int
        Code standing for home.
    unmatched_code : int
        Code for a visit whose location has no purpose.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> codes, home_code, _ = _encode_purposes(nw.from_native(pd.Series(["WORK", "HOME"]), series_only=True))
    >>> codes.to_pylist()[1] == home_code
    True
    """
    source = purposes.to_native()
    if not hasattr(source, "__arrow_c_stream__"):
        source = _as_arrow(purposes)  # a ChunkedArray of PyArrow before 16 has no stream interface
    if isinstance(source, (pa.Array, pa.ChunkedArray)) and pa.types.is_null(source.type):
        source = source.cast(pa.string())  # pandas exports an empty string column without a type
    codes, home_code, unmatched_code = _core.encode_motif_purposes(source)
    return pa.array(_as_arrow(codes)), home_code, unmatched_code


def _durations_arrow(df: nw.DataFrame, duration_col: str | None) -> pa.Array | None:
    """Return the visit durations as ``float64`` with nulls as 0, or None without a duration column."""
    if duration_col is None:
        return None
    return _as_arrow(df.get_column(duration_col).cast(nw.Float64).fill_null(0.0))


def daily_motifs(
    visits: IntoDataFrame,
    *,
    uid_col: str | None = None,
    location_col: str | None = None,
    purpose_col: str | None = None,
    datetime_col: str | None = None,
    end_datetime_col: str | None = None,
    duration_col: str | None = None,
    carry_over_previous_night: bool = False,
) -> IntoDataFrame:
    """Compute one home-anchored mobility motif per user and day.

    A motif (Schneider et al., 2013) is the shape of the directed graph of one day's trips. A
    node is a distinct ``(location, purpose)`` pair.

    1. Resolves the columns, keeps local clock times and groups the rows by user in time order.
    2. Encodes the locations and purposes as integers.
    3. In Rust (``daily_motifs_presorted`` or ``daily_motifs_indexed``), takes as primary home
       the ``"HOME"`` node with the most duration in visits starting between 22:00 and 06:00, or
       the most visited one. Users without a ``"HOME"`` visit produce no rows.
    4. For each day (by visit start), builds the node sequence from home (see
       ``carry_over_previous_night``), closes it at home when it does not end at one, and gives
       graphs of the same shape the same id.

    Parameters
    ----------
    visits : dataframe
        Visits in any eager Narwhals backend.
    uid_col : str, optional
        User-ID column; auto-detected when None. It is required.
    location_col : str, optional
        Location-ID column; auto-detected when None. It is required.
    purpose_col : str, optional
        Purpose column; auto-detected when None. It is required; home is ``"HOME"``.
    datetime_col : str, optional
        Visit start column; auto-detected when None. It is required.
    end_datetime_col : str, optional
        Visit end column; auto-detected when None. It is required.
    duration_col : str, optional
        Visit duration column, used to choose the primary home; auto-detected when None.
    carry_over_previous_night : bool, optional
        Start a day where the previous night was spent instead of at the primary home: at the
        place of the previous visit, if that visit ended at 23:00 of the day before or later. A
        day that ends away from home is still closed at home. Default False.

    Returns
    -------
    dataframe
        In the input's backend, the columns ``[uid_col, "date", "motif_id"]``. The id holds the
        number of nodes in ``motif_id // 2**36``; -1 marks days with more than six nodes.

    Raises
    ------
    ValueError
        When a required column is not found.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import daily_motifs
    >>> visits = pd.DataFrame({
    ...     "user_id": [1, 1, 1],
    ...     "location_id": [10, 20, 10],
    ...     "purpose": ["HOME", "WORK", "HOME"],
    ...     "start_timestamp": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 09:00", "2020-01-01 18:00"]),
    ...     "end_timestamp": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 17:00", "2020-01-01 23:00"]),
    ... })
    >>> result = daily_motifs(visits)
    >>> list(result.columns), (result["motif_id"] // 2**36).tolist()
    (['user_id', 'date', 'motif_id'], [2])
    """
    df = _from_native(visits)
    backend = df.implementation
    columns = _detect_motif_columns(
        df,
        uid_col=uid_col,
        location_col=location_col,
        purpose_col=purpose_col,
        datetime_col=datetime_col,
        end_datetime_col=end_datetime_col,
        duration_col=duration_col,
    )
    uid_dtype = df.schema[columns.uid]
    df = _parsed_datetimes(_drop_null_datetimes(df, columns.start, columns.end), columns.start, columns.end)
    # The order of the visits is that of the instants; their days and hours are those of the local clock.
    timestamps = _timestamp_arrow(df, columns.start)
    df = _as_naive_microseconds(df, columns.start, columns.end)
    df = df.with_columns(nw.col(columns.purpose).cast(nw.String).alias(columns.purpose))

    uid_labels, indices, ends = _build_user_ranges_auto(len(df), _uid_arrow(df, columns.uid), timestamps)

    (location_codes,) = _encode_locations(df.get_column(columns.location))
    purpose_codes, home_purpose_code, _ = _encode_purposes(df.get_column(columns.purpose))
    start_timestamps = _as_arrow(df.get_column(columns.start))
    end_timestamps = _as_arrow(df.get_column(columns.end))
    durations = _durations_arrow(df, columns.duration)

    if indices is None:
        raw_users, raw_dates, raw_motifs = _core.daily_motifs_presorted(
            location_codes,
            purpose_codes,
            start_timestamps,
            end_timestamps,
            durations,
            ends,
            home_purpose_code,
            carry_over_previous_night,
        )
    else:
        raw_users, raw_dates, raw_motifs = _core.daily_motifs_indexed(
            location_codes,
            purpose_codes,
            start_timestamps,
            end_timestamps,
            durations,
            indices,
            ends,
            home_purpose_code,
            carry_over_previous_night,
        )

    return _assemble_motif_result(columns.uid, uid_dtype, uid_labels, backend, raw_users, raw_dates, raw_motifs)


def _assemble_motif_result(
    uid_col: str,
    uid_dtype: nw.dtypes.DType,
    uid_labels: pa.Array | pa.ChunkedArray,
    backend: nw.Implementation,
    raw_users: pa.Array,
    raw_dates: pa.Array,
    raw_motifs: pa.Array,
) -> IntoDataFrame:
    """Build the ``[uid_col, "date", "motif_id"]`` result of the two daily-motif entry points.

    1. Takes the user id of each kernel row and restores the input's uid dtype.
    2. Turns the days since the Unix epoch into dates.

    Parameters
    ----------
    uid_col : str
        Name of the user column.
    uid_dtype : narwhals.dtypes.DType
        Dtype of the input's user column.
    uid_labels : pyarrow.Array or pyarrow.ChunkedArray
        One user id per user range.
    backend : narwhals.Implementation
        Backend of the result.
    raw_users : pyarrow.Array
        User range of each result row, as returned by the kernel.
    raw_dates : pyarrow.Array
        Day of each result row, in days since the Unix epoch.
    raw_motifs : pyarrow.Array
        Motif id of each result row.

    Returns
    -------
    dataframe
        The native dataframe.

    Examples
    --------
    >>> import narwhals as nw, pyarrow as pa
    >>> table = _assemble_motif_result(
    ...     "uid", nw.Int64(), pa.array([7]), nw.Implementation.PYARROW,
    ...     pa.array([0]), pa.array([1], type=pa.int32()), pa.array([-1]),
    ... )
    >>> table.to_pylist()
    [{'uid': 7, 'date': datetime.date(1970, 1, 2), 'motif_id': -1}]
    """
    user_ids = pc.take(uid_labels, pa.array(_as_arrow(raw_users)))
    # Narwhals has no name for some types, such as PyArrow's large binary; the ids taken above already have them.
    user_column = nw.col(uid_col) if uid_dtype == nw.Unknown else nw.col(uid_col).cast(uid_dtype)
    return (
        nw.from_arrow(
            pa.table(
                {
                    uid_col: user_ids,
                    "__date_id": pa.array(_as_arrow(raw_dates)),
                    "motif_id": pa.array(_as_arrow(raw_motifs)),
                }
            ),
            backend=backend,
        )
        .with_columns(
            user_column,
            nw.col("__date_id").cast(nw.Int32).cast(nw.Date).alias("date"),
            nw.col("motif_id").cast(nw.Int64),
        )
        .select([uid_col, "date", "motif_id"])
        .to_native()
    )


def daily_motifs_from_staypoints(
    staypoints: Staypoints,
    locations: Locations,
    *,
    carry_over_previous_night: bool = False,
) -> IntoDataFrame:
    """Compute daily motifs directly from a ``Staypoints``/``Locations`` pair.

    The motifs are those of `daily_motifs`, with each visit's purpose taken from its location.

    1. Checks the inputs, keeps local clock times and groups the staypoints by user in time order.
    2. Encodes the location ids of both tables with one codebook, and the upper-cased purposes of
       ``locations`` (``Locations.identify`` writes ``"home"``; the kernel matches ``"HOME"``).
    3. Builds a ``(user, location) -> purpose`` table from ``locations``, leaving out users
       without staypoints.
    4. Runs the ``*_joined`` kernels, which look each visit's purpose up during the scan, so no
       purpose column is materialized over the staypoints.

    Parameters
    ----------
    staypoints : Staypoints
        Staypoints with a user column and a ``location_id`` column.
    locations : Locations
        User-scoped locations with a ``purpose`` column.
    carry_over_previous_night : bool, optional
        Start a day where the previous night was spent, as in `daily_motifs`. Default False.

    Returns
    -------
    dataframe
        In the staypoints' backend, the columns ``[uid_col, "date", "motif_id"]``.

    Raises
    ------
    ValueError
        When the staypoints lack a user or ``location_id`` column, or the locations are not
        user-scoped or lack the user column.

    Examples
    --------
    >>> motifs = assigned_staypoints.generate_daily_motifs(user_locations)  # doctest: +SKIP
    """
    uid_col = staypoints.uid_col
    if uid_col is None:
        raise ValueError("generate_daily_motifs requires staypoints to have a uid column")
    if locations.scope != "user":
        raise ValueError("generate_daily_motifs requires user-scoped Locations; purposes are user-specific")

    sp_nw = _from_native(staypoints.df)
    if "location_id" not in sp_nw.columns:
        raise ValueError("generate_daily_motifs requires staypoints to have a 'location_id' column")

    loc_nw = _from_native(locations.df)
    if uid_col not in loc_nw.columns:
        raise ValueError(f"generate_daily_motifs requires locations to have a {uid_col!r} column")

    started_at_col = staypoints.started_at_col
    finished_at_col = staypoints.finished_at_col
    sp_nw = _drop_null_datetimes(sp_nw, started_at_col, finished_at_col)
    sp_nw = _parsed_datetimes(sp_nw, started_at_col, finished_at_col)
    timestamps = _timestamp_arrow(sp_nw, started_at_col)  # instants give the order, the local clock the days
    sp_nw = _as_naive_microseconds(sp_nw, started_at_col, finished_at_col)
    uid_dtype = sp_nw.schema[uid_col]
    backend = sp_nw.implementation

    uid_labels, indices, ends = _build_user_ranges_auto(len(sp_nw), _uid_arrow(sp_nw, uid_col), timestamps)

    visit_location_codes, lookup_location_codes = _encode_locations(
        sp_nw.get_column("location_id"), loc_nw.get_column(locations.location_id_col)
    )
    lookup_purpose_codes, home_purpose_code, unmatched_purpose_code = _encode_purposes(
        loc_nw.get_column("purpose").cast(nw.String).str.to_uppercase()
    )

    loc_uid_values = pa.array(_as_arrow(loc_nw.get_column(uid_col)))
    matched_user_idx = pc.index_in(loc_uid_values, value_set=uid_labels)
    keep_mask = pc.is_valid(matched_user_idx)
    lookup_user_idx = pc.cast(pc.filter(matched_user_idx, keep_mask), pa.uint32())
    lookup_location_code = pc.filter(lookup_location_codes, keep_mask)
    lookup_purpose_code = pc.filter(lookup_purpose_codes, keep_mask)

    start_timestamps = _as_arrow(sp_nw.get_column(started_at_col))
    end_timestamps = _as_arrow(sp_nw.get_column(finished_at_col))
    durations = _durations_arrow(sp_nw, _pick_existing_column(sp_nw.columns, DURATION_CANDIDATES))

    if indices is None:
        raw_users, raw_dates, raw_motifs = _core.daily_motifs_presorted_joined(
            visit_location_codes,
            start_timestamps,
            end_timestamps,
            durations,
            lookup_user_idx,
            lookup_location_code,
            lookup_purpose_code,
            ends,
            home_purpose_code,
            unmatched_purpose_code,
            carry_over_previous_night,
        )
    else:
        raw_users, raw_dates, raw_motifs = _core.daily_motifs_indexed_joined(
            visit_location_codes,
            start_timestamps,
            end_timestamps,
            durations,
            lookup_user_idx,
            lookup_location_code,
            lookup_purpose_code,
            indices,
            ends,
            home_purpose_code,
            unmatched_purpose_code,
            carry_over_previous_night,
        )

    return _assemble_motif_result(uid_col, uid_dtype, uid_labels, backend, raw_users, raw_dates, raw_motifs)


def motif_distribution(daily: IntoDataFrame, motif_id_col: str = "motif_id") -> IntoDataFrame:
    """Count the days of each daily mobility motif and give their percentage.

    1. Counts the rows of each motif id and sorts by id.
    2. Divides each count by the total number of rows.

    Parameters
    ----------
    daily : dataframe
        Output of ``daily_motifs`` (one row per user and day), or any table with a motif id column.
    motif_id_col : str, optional
        Column holding the motif ids. Default ``"motif_id"``.

    Returns
    -------
    dataframe
        One row per motif with ``motif_id``, ``count`` (number of user-days) and ``percentage``
        (of all rows), in the input's backend. The id holds the number of nodes (distinct places)
        in ``motif_id // 2**36``; -1 marks days with more than six.

    Raises
    ------
    ValueError
        When ``motif_id_col`` does not exist.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import motif_distribution
    >>> print(motif_distribution(pd.DataFrame({"motif_id": [5, 5, 5, 7]})).to_string(index=False))
     motif_id  count  percentage
            5      3        75.0
            7      1        25.0
    """
    df = _from_native(daily)
    if motif_id_col not in df.columns:
        raise ValueError(f"Motif ID column {motif_id_col!r} does not exist.")
    total = len(df)
    if total == 0:
        empty = pa.table(
            {
                motif_id_col: pa.array([], type=pa.int64()),
                "count": pa.array([], type=pa.int64()),
                "percentage": pa.array([], type=pa.float64()),
            }
        )
        return nw.from_arrow(empty, backend=df.implementation).to_native()
    return (
        df.group_by(motif_id_col)
        .agg(nw.len().alias("count"))
        .sort(motif_id_col)
        .with_columns(
            nw.col("count").cast(nw.Int64),
            (nw.col("count") / total * 100.0).alias("percentage"),
        )
        .to_native()
    )
