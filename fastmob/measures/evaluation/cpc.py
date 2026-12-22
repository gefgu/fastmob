"""Sparse common-part-of-commuters comparisons for Trips and flow data."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, NamedTuple

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.constants import DEST_CANDIDATES, DESTINATION, FLOW, FLOW_CANDIDATES, ORIGIN, ORIGIN_CANDIDATES
from fastmob.utils._common import (
    _all_unsigned_integer_arrow,
    _as_arrow,
    _decoded_arrow,
    _joint_factorize_arrow_values,
    _present_mask,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.flow_dataframe import FlowDataFrame
    from fastmob.core.trips_dataframe import Trips

_FLOW_ROLES = ("origin", "destination", "flow")


class _Edges(NamedTuple):
    """One side of a comparison, as parallel columns.

    Parameters
    ----------
    origin : pyarrow.Array
        Origin id of each trip or flow row.
    destination : pyarrow.Array
        Destination id of each row.
    weight : pyarrow.Array, pyarrow.ChunkedArray or None
        ``float64`` flow of each row, or None when every row counts 1 (trips).
    """

    origin: pa.Array
    destination: pa.Array
    weight: pa.Array | pa.ChunkedArray | None


def _resolve_flow_column(
    columns: list[str], which: str, role: str, requested: str | None, canonical: str, candidates: list[str]
) -> str:
    """Pick the column that plays ``role`` in a flow table.

    1. A requested name is taken as it is, and must exist.
    2. Otherwise the canonical name wins when present.
    3. Otherwise exactly one of the candidate names must be present.

    Parameters
    ----------
    columns : list of str
        Columns of the table.
    which : str
        ``"observed"`` or ``"predicted"``, for the error messages.
    role : str
        ``"origin"``, ``"destination"`` or ``"flow"``.
    requested : str or None
        Name given by the caller.
    canonical : str
        fastmob's own name for the role.
    candidates : list of str
        Other recognised names.

    Returns
    -------
    str
        The column name.

    Raises
    ------
    ValueError
        If the requested column is missing, or no column or several columns match.

    Examples
    --------
    >>> _resolve_flow_column(["area_o", "count"], "observed", "flow", None, "flow", ["count", "weight"])
    'count'
    """
    if requested is not None:
        if requested not in columns:
            raise ValueError(f"{which}: {role} column {requested!r} not found; available columns: {columns}")
        return requested
    if canonical in columns:
        return canonical
    found = [name for name in candidates if name in columns]
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(
            f"{which}: ambiguous {role} column, {found} all look like it. Name the one to use with "
            f"{which}_columns= ({role!r} key)."
        )
    raise ValueError(
        f"{which}: could not find a {role} column (looked for {[canonical, *candidates]}); available columns: "
        f"{columns}. Name it with {which}_columns= ({role!r} key)."
    )


def _flow_table_edges(
    table: FlowDataFrame | IntoDataFrame, which: str, names: Mapping[str, str] | None
) -> tuple[nw.Series, nw.Series, pa.Array]:
    """Read the origin, destination and flow columns of a flow table.

    1. Check the keys of ``names``.
    2. Unwrap a ``FlowDataFrame``.
    3. Resolve the three columns with `_resolve_flow_column`; they must differ and the flow must be numeric.

    Parameters
    ----------
    table : FlowDataFrame or dataframe
        Any eager dataframe with the three columns.
    which : str
        ``"observed"`` or ``"predicted"``, for the error messages.
    names : mapping of str to str or None
        Column names by role.

    Returns
    -------
    origin : narwhals.Series
        Origin ids.
    destination : narwhals.Series
        Destination ids.
    flow : pyarrow.Array
        ``float64`` flows.

    Raises
    ------
    TypeError
        If ``table`` is not a dataframe or ``names`` is not a mapping.
    ValueError
        If a role cannot be resolved or the flow column is not numeric.

    Examples
    --------
    >>> import pandas as pd
    >>> origin, destination, flow = _flow_table_edges(
    ...     pd.DataFrame({"origin": ["a"], "destination": ["b"], "count": [3]}), "observed", None
    ... )
    >>> flow.to_pylist()
    [3.0]
    """
    from fastmob.core.flow_dataframe import FlowDataFrame

    if names is not None and not isinstance(names, Mapping):
        raise TypeError(f"{which}_columns must be a mapping such as {{'flow': 'count'}}, not {type(names).__name__}")
    unknown = set(names or {}) - set(_FLOW_ROLES)
    if unknown:
        raise ValueError(f"{which}_columns keys must be among {_FLOW_ROLES}, got {sorted(unknown)}")
    native = table.df if isinstance(table, FlowDataFrame) else table
    try:
        frame = nw.from_native(native, eager_only=True)
    except TypeError as error:
        raise TypeError(
            f"{which} must be a FlowDataFrame or an eager dataframe with origin, destination and flow columns, "
            f"not {type(table).__name__}"
        ) from error
    columns = list(frame.columns)
    names = names or {}
    origin = _resolve_flow_column(columns, which, "origin", names.get("origin"), ORIGIN, ORIGIN_CANDIDATES)
    destination = _resolve_flow_column(
        columns, which, "destination", names.get("destination"), DESTINATION, DEST_CANDIDATES
    )
    flow = _resolve_flow_column(columns, which, "flow", names.get("flow"), FLOW, FLOW_CANDIDATES)
    if len({origin, destination, flow}) < 3:
        raise ValueError(
            f"{which}: origin, destination and flow must be three different columns, got {[origin, destination, flow]}"
        )
    if not frame.schema[flow].is_numeric():
        raise ValueError(f"{which} flow column {flow!r} must be numeric, not {frame.schema[flow]}")
    return (
        frame.get_column(origin),
        frame.get_column(destination),
        pc.cast(_as_arrow(frame.get_column(flow)), pa.float64()),
    )


def _trip_endpoints(trips: Trips, caller: str) -> tuple[nw.Series, nw.Series]:
    """Return the origin and destination location ids of a ``Trips`` table."""
    frame = nw.from_native(trips.df, eager_only=True)
    origin, destination = "origin_location_id", "destination_location_id"
    if origin not in frame.columns or destination not in frame.columns:
        raise ValueError(f"{caller} requires Trips with origin_location_id and destination_location_id columns")
    return frame.get_column(origin), frame.get_column(destination)


def _endpoint_kind(dtype: pa.DataType) -> str | pa.DataType:
    """Classify an id type: ``"integer"``, ``"string"`` or, for anything else, the type itself."""
    if pa.types.is_integer(dtype):
        return "integer"
    if (
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or getattr(pa.types, "is_string_view", lambda _: False)(dtype)
    ):
        return "string"
    return dtype


def _harmonised_endpoints(
    observed_origin: nw.Series | pa.Array,
    observed_destination: nw.Series | pa.Array,
    predicted_origin: nw.Series | pa.Array,
    predicted_destination: nw.Series | pa.Array,
) -> list[pa.Array]:
    """Preserve endpoint identities across backends and Arrow representations.

    1. Decodes each column to a plain Arrow array.
    2. Rejects origins (or destinations) whose kinds of id differ between the two tables.
    3. Casts the four columns to one type, so that equal ids compare equal.
    4. When they cannot share a type, replaces the values by codes instead.

    Parameters
    ----------
    observed_origin : narwhals.Series or pyarrow.Array
        Origin ids of the observed table.
    observed_destination : narwhals.Series or pyarrow.Array
        Destination ids of the observed table.
    predicted_origin : narwhals.Series or pyarrow.Array
        Origin ids of the predicted table.
    predicted_destination : narwhals.Series or pyarrow.Array
        Destination ids of the predicted table.

    Returns
    -------
    list of pyarrow.Array
        The four columns in the order given, all of one Arrow type.

    Raises
    ------
    ValueError
        When the ids of the two tables have incompatible types.

    Examples
    --------
    >>> import pyarrow as pa
    >>> a, b, c, d = _harmonised_endpoints(pa.array([1], pa.int32()), pa.array([2]), pa.array([1]), pa.array([2]))
    >>> a.type, c.type
    (DataType(int64), DataType(int64))
    """
    columns = (observed_origin, observed_destination, predicted_origin, predicted_destination)
    arrays = [_decoded_arrow(column) for column in columns]
    kinds = [_endpoint_kind(a.type) if pc.any(_present_mask(a)).as_py() else None for a in arrays]
    for role, observed, predicted in (("origin", 0, 2), ("destination", 1, 3)):
        left, right = kinds[observed], kinds[predicted]
        if left is not None and right is not None and left != right:
            raise ValueError(
                f"the location ids of the two tables have incompatible types for {role}: "
                f"observed {role} is {arrays[observed].type}, predicted {role} is {arrays[predicted].type}. "
                "Cast both id columns to the same type first (integer ids that contain missing values become floats)."
            )

    active = [a for a, kind in zip(arrays, kinds) if kind is not None]
    distinct = {kind for kind in kinds if kind is not None}
    if not active:
        target = pa.uint64()
    elif distinct == {"integer"}:
        target = pa.uint64() if all(pa.types.is_unsigned_integer(a.type) for a in active) else pa.int64()
    elif distinct == {"string"}:
        target = pa.string() if all(pa.types.is_string(a.type) for a in active) else pa.large_string()
    elif len(distinct) == 1:
        target = active[0].type
    else:
        target = None
    if target is not None:
        try:
            return [
                pa.nulls(len(a), type=target) if kind is None else pc.cast(a, target) for a, kind in zip(arrays, kinds)
            ]
        except pa.ArrowInvalid:
            if distinct != {"integer"}:
                raise

    # Factorize each type namespace separately, then give its codes a disjoint
    # range so equal-looking values from different namespaces are never loops.
    result = [pa.nulls(len(a), type=pa.uint64()) for a in arrays]
    offset = 0
    for kind in dict.fromkeys(kinds):
        if kind is None:
            continue
        indices = [i for i, value in enumerate(kinds) if value == kind]
        if kind == "integer":
            codebook = {}
            for i in indices:
                values = [
                    None if value is None else codebook.setdefault(value, offset + len(codebook))
                    for value in arrays[i].to_pylist()
                ]
                result[i] = pa.array(values, type=pa.uint64())
            offset += len(codebook)
        else:
            same_kind = [pc.cast(arrays[i], pa.large_string()) if kind == "string" else arrays[i] for i in indices]
            encoded = _joint_factorize_arrow_values(*same_kind)
            for i, codes in zip(indices, encoded):
                result[i] = pc.add(pc.cast(codes, pa.uint64()), pa.scalar(offset, type=pa.uint64()))
            offset += max(pc.max(codes).as_py() for codes in encoded) + 1
    return result


def _comparable_edges(
    observed: Trips | FlowDataFrame | IntoDataFrame,
    predicted: Trips | FlowDataFrame | IntoDataFrame,
    caller: str,
    observed_columns: Mapping[str, str] | None,
    predicted_columns: Mapping[str, str] | None,
) -> tuple[_Edges, _Edges]:
    """Read the two inputs of CPC or CPL into edge lists whose ids can be compared.

    1. Read the endpoints of two ``Trips``, or the endpoints and flows of two flow tables.
    2. Bring the four id columns to one type with `_harmonised_endpoints`.

    Parameters
    ----------
    observed : Trips, FlowDataFrame or dataframe
        First input.
    predicted : Trips, FlowDataFrame or dataframe
        Second input, of the same kind.
    caller : str
        ``"CPC"`` or ``"CPL"``, for the error messages.
    observed_columns : mapping of str to str or None
        Column names of ``observed``; flow tables only.
    predicted_columns : mapping of str to str or None
        Column names of ``predicted``; flow tables only.

    Returns
    -------
    tuple of _Edges
        The observed and the predicted edges.

    Raises
    ------
    TypeError
        If one input is ``Trips`` and the other is not.
    ValueError
        If a column is missing or the ids cannot be compared.

    Examples
    --------
    >>> import pandas as pd
    >>> flows = pd.DataFrame({"origin": ["a"], "destination": ["b"], "flow": [2]})
    >>> observed, predicted = _comparable_edges(flows, flows, "CPC", None, None)
    >>> observed.origin.to_pylist(), predicted.weight.to_pylist()
    (['a'], [2.0])
    """
    from fastmob.core.trips_dataframe import Trips

    trips = (isinstance(observed, Trips), isinstance(predicted, Trips))
    if all(trips):
        if observed_columns or predicted_columns:
            raise ValueError(f"{caller}: observed_columns and predicted_columns apply to flow tables, not Trips")
        origin_a, destination_a = _trip_endpoints(observed, caller)
        origin_b, destination_b = _trip_endpoints(predicted, caller)
        weights_a = weights_b = None
    elif any(trips):
        raise TypeError(
            f"{caller} compares two Trips or two flow tables (FlowDataFrame or dataframes with origin, destination "
            "and flow columns); convert Trips explicitly to a flow table with od_matrix to mix them."
        )
    else:
        origin_a, destination_a, weights_a = _flow_table_edges(observed, "observed", observed_columns)
        origin_b, destination_b, weights_b = _flow_table_edges(predicted, "predicted", predicted_columns)
    origin_a, destination_a, origin_b, destination_b = _harmonised_endpoints(
        origin_a, destination_a, origin_b, destination_b
    )
    return _Edges(origin_a, destination_a, weights_a), _Edges(origin_b, destination_b, weights_b)


def _run_edge_kernel(
    observed: _Edges,
    predicted: _Edges,
    *,
    kernel: Callable[..., float],
    kernel_u64: Callable[..., float],
) -> float:
    """Call the edge-list kernel that matches the id type.

    1. Unsigned integer ids (such as H3 cells) go to ``kernel_u64`` as they are.
    2. Other ids are first replaced by codes shared by the four columns, for ``kernel``.

    Parameters
    ----------
    observed : _Edges
        Observed edges.
    predicted : _Edges
        Predicted edges, with ids of the same type.
    kernel : callable
        Rust kernel taking ``uint32`` codes.
    kernel_u64 : callable
        Rust kernel taking ``uint64`` ids.

    Returns
    -------
    float
        The kernel's result.

    Examples
    --------
    >>> import pyarrow as pa
    >>> from fastmob._core import common_part_of_links, common_part_of_links_u64
    >>> edges = _Edges(pa.array(["a"]), pa.array(["b"]), None)
    >>> _run_edge_kernel(edges, edges, kernel=common_part_of_links, kernel_u64=common_part_of_links_u64)
    1.0
    """
    ids = (observed.origin, observed.destination, predicted.origin, predicted.destination)
    if _all_unsigned_integer_arrow(*ids):
        ids = tuple(pc.cast(column, pa.uint64()) for column in ids)
        kernel = kernel_u64
    else:
        ids = _joint_factorize_arrow_values(*ids)
    origin_a, destination_a, origin_b, destination_b = ids
    return float(kernel(origin_a, destination_a, observed.weight, origin_b, destination_b, predicted.weight))


def common_part_of_commuters(
    observed: Trips | FlowDataFrame | IntoDataFrame,
    predicted: Trips | FlowDataFrame | IntoDataFrame,
    *,
    observed_columns: Mapping[str, str] | None = None,
    predicted_columns: Mapping[str, str] | None = None,
) -> float:
    """Return the common part of commuters (CPC) between observed and predicted flows.

    CPC is ``2 * sum(min(observed, predicted)) / (sum(observed) + sum(predicted))`` over origin-destination
    pairs: 1 when the two flow tables are identical, 0 when they share no trips. Self-loops and missing
    endpoints are ignored.

    Flow tables can be ``FlowDataFrame`` objects or ordinary eager dataframes (pandas, Polars, PyArrow).
    The origin, destination and flow columns of each table are found by name: ``origin``, ``destination`` and
    ``flow`` first, then ``origin_area``/``area_o``/... for the endpoints (the names ``od_matrix`` produces) and
    ``count``, ``flows``, ``weight`` or ``trips`` for the flow. The two tables may use different names. When
    several names match (for example both ``count`` and ``weight``) a ``ValueError`` asks you to choose with
    ``observed_columns`` or ``predicted_columns``.

    1. Read both inputs into edge lists with comparable ids.
    2. In Rust, sum the weights per origin-destination pair and compare the pairs.

    Parameters
    ----------
    observed : Trips, FlowDataFrame or DataFrame
        Two ``Trips`` tables (each trip counts 1) or two flow tables (weighted by their flow column). Both must be
        of the same kind; a ``FlowDataFrame`` can be compared with an ordinary dataframe.
    predicted : Trips, FlowDataFrame or DataFrame
        The second table, as above.
    observed_columns : mapping of str to str, optional
        Column names of ``observed``, with any of the keys ``"origin"``, ``"destination"`` and ``"flow"``.
        Columns that are not named are detected.
    predicted_columns : mapping of str to str, optional
        The same for ``predicted``.

    Returns
    -------
    float
        CPC between 0 and 1 (higher is more similar). It depends on the zone size: finer zones give lower values.

    Raises
    ------
    TypeError
        If the inputs are not both Trips or both flow tables.
    ValueError
        If a column cannot be found, several columns match one role, the flow column is not numeric, a flow is
        negative or infinite, or the ids of the two tables have incompatible types.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import common_part_of_commuters
    >>> observed = pd.DataFrame({"origin": ["a", "a"], "destination": ["b", "c"], "flow": [10, 5]})
    >>> predicted = pd.DataFrame({"origin_area": ["a", "a"], "destination_area": ["b", "c"], "count": [10, 10]})
    >>> round(common_part_of_commuters(observed, predicted), 3)
    0.857
    """
    from fastmob._core import common_part_of_commuters as _cpc
    from fastmob._core import common_part_of_commuters_u64 as _cpc_u64

    edges = _comparable_edges(observed, predicted, "CPC", observed_columns, predicted_columns)
    return _run_edge_kernel(*edges, kernel=_cpc, kernel_u64=_cpc_u64)


def common_part_of_links(
    observed: Trips | FlowDataFrame | IntoDataFrame,
    predicted: Trips | FlowDataFrame | IntoDataFrame,
    *,
    observed_columns: Mapping[str, str] | None = None,
    predicted_columns: Mapping[str, str] | None = None,
) -> float:
    """Return the common part of links (CPL) between observed and predicted flows.

    CPL is ``2 * |links in both| / (|links observed| + |links predicted|)``: the share of origin-destination
    links that exist in both tables, whatever their weight. It is 1 when both have exactly the same links.
    Inputs and column detection are the same as for `common_part_of_commuters`.

    1. Read both inputs into edge lists with comparable ids.
    2. In Rust, count the distinct pairs of each and the pairs present in both.

    Parameters
    ----------
    observed : Trips, FlowDataFrame or DataFrame
        Two ``Trips`` tables or two flow tables of the same kind.
    predicted : Trips, FlowDataFrame or DataFrame
        The second table.
    observed_columns : mapping of str to str, optional
        Column names of ``observed`` (keys ``"origin"``, ``"destination"``, ``"flow"``).
    predicted_columns : mapping of str to str, optional
        The same for ``predicted``.

    Returns
    -------
    float
        CPL between 0 and 1 (higher is more similar).

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import common_part_of_links
    >>> observed = pd.DataFrame({"origin": ["a", "a"], "destination": ["b", "c"], "flow": [10, 5]})
    >>> predicted = pd.DataFrame({"origin": ["a"], "destination": ["b"], "flow": [1]})
    >>> round(common_part_of_links(observed, predicted), 3)
    0.667
    """
    from fastmob._core import common_part_of_links as _cpl
    from fastmob._core import common_part_of_links_u64 as _cpl_u64

    edges = _comparable_edges(observed, predicted, "CPL", observed_columns, predicted_columns)
    return _run_edge_kernel(*edges, kernel=_cpl, kernel_u64=_cpl_u64)


def common_part_of_commuters_distance(observed: Trips, predicted: Trips) -> float:
    """Compare the trip-distance distributions of two sets of trips (CPCD).

    Distances are grouped in 2 km bins and the result is ``sum(min(count_observed, count_predicted)) /
    number of observed trips``: 1 for identical distance distributions, 0 for none in common.

    1. Read the ``distance_km`` column of both tables.
    2. In Rust, bin the distances and add up the overlap of the two histograms.

    Parameters
    ----------
    observed : Trips
        Trips with a ``distance_km`` column (kilometres).
    predicted : Trips
        Trips with a ``distance_km`` column (kilometres).

    Returns
    -------
    float
        CPCD between 0 and 1 (higher is more similar when the two sets have similar numbers of trips).

    Raises
    ------
    TypeError
        If an input is not ``Trips``.
    ValueError
        If an input has no ``distance_km`` column.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Trips
    >>> from fastmob.measures.evaluation import common_part_of_commuters_distance
    >>> trips = Trips(pd.DataFrame({"distance_km": [1.0, 5.0]}), validate=False)
    >>> common_part_of_commuters_distance(trips, trips)
    1.0
    """
    from fastmob._core import common_part_of_commuters_distance as _cpcd
    from fastmob.core.trips_dataframe import Trips

    if not isinstance(observed, Trips) or not isinstance(predicted, Trips):
        raise TypeError("CPCD compares two Trips with distance_km columns")
    values = []
    for trips in (observed, predicted):
        df = nw.from_native(trips.df, eager_only=True)
        if "distance_km" not in df.columns:
            raise ValueError("CPCD requires Trips with a distance_km column")
        values.append(pc.cast(_as_arrow(df.get_column("distance_km")), pa.float64()))
    return float(_cpcd(*values))
