"""Compare flow models (gravity, radiation, ...) with observed origin-destination flows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, TypedDict

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob.constants import DESTINATION, FLOW, ORIGIN
from fastmob.measures.evaluation.cpc import common_part_of_commuters, common_part_of_links
from fastmob.utils._common import _as_arrow, _poisson_deviance, _present_mask

if TYPE_CHECKING:
    from fastmob.core.flow_dataframe import FlowDataFrame


class _Scores(TypedDict):
    """The scores of one model, in the column order of `compare_flow_models` (after ``model``)."""

    n_pairs: int
    observed_flow: float
    model_flow: float
    cpc: float
    cpl: float
    r_squared: float
    spearman: float
    poisson_deviance: float
    pseudo_r_squared: float


def _summed_pairs(flows: FlowDataFrame) -> pa.Table:
    """Reduce a flow table to one row per origin-destination pair.

    1. Count a NaN flow as zero.
    2. Drop self-loops and pairs with a missing (null or NaN) end, which name no link.
    3. Sum the flows of each pair.

    Parameters
    ----------
    flows : FlowDataFrame
        Flows with ``origin``, ``destination`` and ``flow`` columns.

    Returns
    -------
    pyarrow.Table
        Columns ``origin``, ``destination`` and ``flow``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import FlowDataFrame
    >>> table = pd.DataFrame({"origin": ["a", "a", "b"], "destination": ["b", "b", "b"], "flow": [1, 2, 4]})
    >>> _summed_pairs(FlowDataFrame(table, tile_id="tile_id")).to_pylist()
    [{'origin': 'a', 'destination': 'b', 'flow': 3.0}]
    """
    frame = nw.from_native(flows.df, eager_only=True)
    table = pa.table(
        {
            "origin": _as_arrow(frame.get_column(ORIGIN)),
            "destination": _as_arrow(frame.get_column(DESTINATION)),
            "flow": pc.cast(_as_arrow(frame.get_column(FLOW)), pa.float64()),
        }
    )
    table = table.set_column(2, "flow", pc.if_else(pc.is_nan(table["flow"]), 0.0, table["flow"]))
    table = table.filter(
        pc.and_(
            pc.and_(_present_mask(table["origin"]), _present_mask(table["destination"])),
            pc.not_equal(table["origin"], table["destination"]),
        )
    )
    return (
        table.group_by(["origin", "destination"])
        .aggregate([("flow", "sum")])
        .rename_columns(["origin", "destination", "flow"])
    )


def _catalogue_pairs(observed: FlowDataFrame, id_type: pa.DataType) -> pa.Table:
    """Return every ordered pair of different locations of the catalogue of ``observed``."""
    if getattr(observed, "locations", None) is None:
        raise ValueError('pairs="catalogue" needs observed flows with a locations catalogue; use pairs="union"')
    ids = np.asarray(observed.locations.model_input().location_ids().to_list())
    origin, destination = np.meshgrid(ids, ids, indexing="ij")
    off_diagonal = ~np.eye(len(ids), dtype=bool)
    return pa.table(
        {
            "origin": pa.array(origin[off_diagonal]).cast(id_type),
            "destination": pa.array(destination[off_diagonal]).cast(id_type),
        }
    )


def _ranks(values: np.ndarray) -> np.ndarray:
    """Return the 0-based rank of each value, tied values getting the average of their ranks."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    sorted_values = values[order]
    start = 0
    for end in np.flatnonzero(np.diff(sorted_values)) + 1:
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    ranks[order[start:]] = (start + len(values) - 1) / 2.0
    return ranks


def _score(observed: pa.Table, predicted: pa.Table, universe: pa.Table) -> _Scores:
    """Score one model on the pairs of ``universe``.

    1. Align the observed and predicted flows on the pairs, with 0 where a table has none.
    2. Compute the deviance, against that of predicting the mean observed flow everywhere.
    3. Compute the correlations, which are NaN when either side is constant.
    4. Compute CPC and CPL.

    Parameters
    ----------
    observed : pyarrow.Table
        Observed pairs, from `_summed_pairs`.
    predicted : pyarrow.Table
        The model's pairs, from `_summed_pairs`.
    universe : pyarrow.Table
        The distinct ``origin``, ``destination`` pairs to score on.

    Returns
    -------
    _Scores
        The scores.

    Examples
    --------
    >>> import pyarrow as pa
    >>> flows = pa.table({"origin": ["a", "b"], "destination": ["b", "a"], "flow": [1.0, 2.0]})
    >>> _score(flows, flows, flows.select(["origin", "destination"]))["poisson_deviance"]
    0.0
    """
    keys = ["origin", "destination"]
    joined = universe.join(observed.rename_columns([*keys, "observed"]), keys=keys, join_type="left outer").join(
        predicted.rename_columns([*keys, "predicted"]), keys=keys, join_type="left outer"
    )
    y = np.nan_to_num(joined["observed"].to_numpy(zero_copy_only=False).astype(float))
    mu = np.nan_to_num(joined["predicted"].to_numpy(zero_copy_only=False).astype(float))

    # A model flow of 0 on a pair with observed flow would make the deviance infinite.
    deviance = _poisson_deviance(y, np.clip(mu, 1e-12, None))
    null_deviance = _poisson_deviance(y, np.clip(np.full_like(y, y.mean()), 1e-12, None))
    varying = y.std() > 0 and mu.std() > 0
    r = np.corrcoef(y, mu)[0, 1] if varying else float("nan")
    rho = np.corrcoef(_ranks(y), _ranks(mu))[0, 1] if varying else float("nan")
    return _Scores(
        n_pairs=len(y),
        observed_flow=float(y.sum()),
        model_flow=float(mu.sum()),
        cpc=float(common_part_of_commuters(observed, predicted)),
        cpl=float(common_part_of_links(observed, predicted)),
        r_squared=float(r * r),
        spearman=float(rho),
        poisson_deviance=deviance,
        pseudo_r_squared=1.0 - deviance / null_deviance if null_deviance > 0 else float("nan"),
    )


def compare_flow_models(
    observed: FlowDataFrame,
    models: FlowDataFrame | Mapping[str, FlowDataFrame],
    pairs: Literal["catalogue", "union"] = "catalogue",
) -> pa.Table:
    """Score one or several flow models against observed origin-destination flows.

    Every model is scored on the same set of pairs, leaving out self-loops, and a pair that is missing from a table
    has flow 0 there. By default (``pairs="catalogue"``) the pairs are all the pairs of the locations of
    ``observed``, so the score of a model does not depend on which other models are scored with it; report the
    ``n_pairs`` column with the scores. With ``pairs="union"`` they are the pairs that have flow in the observed table
    or in any model, which is the only choice when ``observed`` has no locations, but then a model's score changes
    when another model is added. The Poisson deviance and pseudo R-squared
    treat the flows as counts, so compare models whose total flow is on the scale of the observed one (for
    example generated with the observed outflows).

    Two cautions. The common part of links (CPL) compares which pairs have flow. Expected flows
    (``out_format="flows"``) are positive on every pair, so their CPL is fixed by the number of observed pairs and
    says nothing about the model; use sampled (integer) flows for CPL. And a model that was fitted to the observed
    flows is scored in-sample: compare it with a parameter-free model, or score it on flows that were held out,
    before concluding that it is better.

    1. Sum each table to one flow per pair, without self-loops.
    2. Build the set of pairs to score on.
    3. Score each model on those pairs.

    Parameters
    ----------
    observed : FlowDataFrame
        Observed flows with ``origin``, ``destination`` and ``flow`` columns.
    models : FlowDataFrame or mapping of str to FlowDataFrame
        The model flows to score, by name. A single FlowDataFrame is named ``"model"``.
    pairs : {"catalogue", "union"}, optional
        The pairs on which the scores are computed, as above. Default ``"catalogue"``.

    Returns
    -------
    pyarrow.Table
        One row per model with ``model``, ``n_pairs`` (pairs scored), ``observed_flow`` and
        ``model_flow`` (totals), ``cpc`` (common part of commuters, 0 to 1), ``cpl`` (common part of links),
        ``r_squared`` (squared Pearson correlation of the pair flows), ``spearman`` (rank correlation),
        ``poisson_deviance`` and ``pseudo_r_squared`` (one minus the deviance over the deviance of a model that
        predicts the mean observed flow for every pair).

    Raises
    ------
    TypeError
        If ``observed`` or a model is not a FlowDataFrame.
    ValueError
        If ``pairs`` is not ``"catalogue"`` or ``"union"``, or ``"catalogue"`` is asked for and ``observed`` has no
        locations.

    See Also
    --------
    fastmob.models.Gravity.fit : Fit a gravity model and get confidence intervals.
    common_part_of_commuters : The CPC on its own.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import FlowDataFrame
    >>> from fastmob.measures.evaluation import compare_flow_models
    >>> table = pd.DataFrame({"origin": ["a", "a", "b"], "destination": ["b", "c", "c"], "flow": [10, 5, 7]})
    >>> flows = FlowDataFrame(table, tile_id="tile_id")
    >>> compare_flow_models(flows, flows, pairs="union").column("cpc").to_pylist()
    [1.0]
    """
    from fastmob.core.flow_dataframe import FlowDataFrame

    if not isinstance(observed, FlowDataFrame):
        raise TypeError("observed must be a FlowDataFrame")
    named = {"model": models} if isinstance(models, FlowDataFrame) else dict(models)
    if not all(isinstance(m, FlowDataFrame) for m in named.values()):
        raise TypeError("every model must be a FlowDataFrame")
    if pairs not in ("catalogue", "union"):
        raise ValueError('pairs must be "catalogue" or "union"')

    observed_pairs = _summed_pairs(observed)
    model_pairs = {name: _summed_pairs(model) for name, model in named.items()}
    candidates = [table.select(["origin", "destination"]) for table in (observed_pairs, *model_pairs.values())]
    if pairs == "catalogue":
        candidates.append(_catalogue_pairs(observed, observed_pairs["origin"].type))
    universe = pa.concat_tables(candidates).group_by(["origin", "destination"]).aggregate([])

    scores = [_score(observed_pairs, predicted, universe) for predicted in model_pairs.values()]
    columns = {"model": list(model_pairs)}
    for key in _Scores.__annotations__:
        columns[key] = [score[key] for score in scores]
    return pa.table(columns)
