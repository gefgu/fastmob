"""Next-location prediction with a Markov chain over each user's own sequence of location ids.

`NextLocationPredictor` is an order-k chain with backoff to lower orders on an unseen context; order 0 is the
most-frequent-location baseline. It is a port of HuMobi's ``MarkovChain`` and ``TopLoc`` predictors.

It predicts the next entry of a location sequence; `MarkovDiaryGenerator` (another Markov chain, over hour of
day and home/away) instead generates synthetic diaries. The counting and the predictions run in Rust
(``fastmob-core/src/models/next_location.rs``).
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import NextLocationModels
from fastmob.constants import LOCATION_CANDIDATES, UID_CANDIDATES
from fastmob.utils._common import (
    _drop_null_datetimes,
    _factorize_arrow_values,
    _from_native,
    _hashable,
    _pick_existing_column,
    _timestamp_arrow,
)
from fastmob.utils._user_ranges import _build_indexed_user_ranges, _build_presorted_user_ends, _uid_arrow

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame


def _batched_tail_contexts(
    codes: pa.Array, indices: pa.Array, ends: pa.Array, order: int
) -> tuple[pa.Array, pa.Array, pa.Array]:
    """Take the last ``order`` location codes of every user, the context of a prediction.

    1. Find where each user's tail starts inside ``indices``.
    2. List the positions of all tails in one array.
    3. Gather the codes at those positions with `pc.take`.

    This works on the flat arrays, so it costs ``O(users * order)`` and never builds the per-user sequences.

    Parameters
    ----------
    codes : pyarrow.Array
        Location code of each row.
    indices : pyarrow.Array
        Row numbers, grouped by user and ordered by time within each user.
    ends : pyarrow.Array
        End of each user's run inside ``indices``.
    order : int
        Most codes to take per user.

    Returns
    -------
    context_codes : pyarrow.Array
        The tails, one user after another.
    context_starts : pyarrow.Array
        ``uint64`` start of each user's tail in ``context_codes``.
    context_ends : pyarrow.Array
        ``uint64`` end of each user's tail.

    Examples
    --------
    >>> import pyarrow as pa
    >>> codes = pa.array([0, 1, 2, 3], pa.uint32())
    >>> context, starts, ends = _batched_tail_contexts(codes, pa.array([0, 1, 2, 3]), pa.array([3, 4]), order=2)
    >>> context.to_pylist(), starts.to_pylist(), ends.to_pylist()
    ([1, 2, 3], [0, 2], [2, 3])
    """
    user_ends = np.asarray(ends.to_numpy(zero_copy_only=False), dtype=np.int64)
    n_users = len(user_ends)
    user_starts = np.empty(n_users, dtype=np.int64)
    if n_users:
        user_starts[0] = 0
        user_starts[1:] = user_ends[:-1]

    tail_starts = np.maximum(user_starts, user_ends - order) if order > 0 else user_ends.copy()
    tail_lengths = user_ends - tail_starts

    context_ends = np.cumsum(tail_lengths)
    context_starts = context_ends - tail_lengths
    total = int(tail_lengths.sum())

    if total == 0:
        context_codes = pa.array([], type=pa.uint32())
    else:
        offset_in_tail = np.arange(total, dtype=np.int64) - np.repeat(context_starts, tail_lengths)
        positions = pa.array(np.repeat(tail_starts, tail_lengths) + offset_in_tail, type=pa.uint64())
        # `take` on the Arrow arrays: converting `indices` to NumPy would copy every row for a few values.
        context_codes = pc.take(codes, pc.take(indices, positions))

    return context_codes, pa.array(context_starts, type=pa.uint64()), pa.array(context_ends, type=pa.uint64())


class NextLocationPredictor:
    """Order-k Markov next-location predictor with optional backoff.

    Parameters
    ----------
    order : int, optional
        Markov chain order: number of most-recent locations used as
        context. ``order=0`` degenerates to a most-frequent-location
        baseline (HuMobi's ``TopLoc``). Default ``1``.
    backoff : bool, optional
        When an exact order-``order`` context was never observed, fall back
        to progressively lower orders (down to order 0) instead of
        returning no prediction. Default ``True``.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.models import NextLocationPredictor
    >>> df = pd.DataFrame({
    ...     "uid": ["u1"] * 6,
    ...     "location_id": ["A", "B", "C", "A", "B", "C"],
    ...     "started_at": pd.date_range("2020-01-01", periods=6, freq="h"),
    ... })
    >>> model = NextLocationPredictor(order=1).fit(df)
    >>> model.predict()["location_id"].tolist()
    ['A']
    """

    def __init__(self, order: int = 1, backoff: bool = True) -> None:
        if order < 0:
            raise ValueError("order must be >= 0")
        self.order = order
        self.backoff = backoff
        self._fitted = False

    def fit(
        self,
        traj: IntoDataFrame | BaseDataFrame,
        location_col: str | None = None,
        uid_col: str | None = None,
        started_at_col: str | None = None,
    ) -> NextLocationPredictor:
        """Fit one Markov model per user from each user's location-id sequence.

        1. Resolve the columns, taking the defaults of a `Staypoints` input, and drop rows without a location.
        2. Turn location ids into integer codes.
        3. Group the rows by user, ordered by ``started_at_col`` when there is one.
        4. Count the transitions of every user in Rust (``NextLocationModels``).

        Parameters
        ----------
        traj : dataframe or Staypoints
            Source data; any Narwhals-compatible eager backend, or a
            `fastmob.core.Staypoints` instance.
        location_col : str, optional
            Column holding each row's location identifier. Auto-detected
            when None.
        uid_col : str, optional
            User-ID column. Auto-detected when None; when absent, the whole
            frame is treated as one user.
        started_at_col : str, optional
            Datetime column to sort each user's sequence by. When None,
            rows are assumed already in chronological order per user
            (matching `Staypoints`' own ``started_at_col``, when ``traj``
            is a `Staypoints` instance).

        Returns
        -------
        NextLocationPredictor
            ``self``, fitted.

        Raises
        ------
        ValueError
            If no location column is given or found.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.models import NextLocationPredictor
        >>> visits = pd.DataFrame({
        ...     "user_id": ["ann"] * 5,
        ...     "location_id": ["home", "work", "home", "work", "home"],
        ... })

        >>> predictor = NextLocationPredictor().fit(visits)
        >>> predictor.uid_col, predictor.location_col
        ('user_id', 'location_id')
        """
        native_df = traj.df if hasattr(traj, "df") else traj
        if location_col is None:
            location_col = getattr(traj, "location_id_col", None)
        if started_at_col is None:
            started_at_col = getattr(traj, "started_at_col", None)
        if uid_col is None:
            uid_col = getattr(traj, "uid_col", None)

        df = _from_native(native_df)
        if location_col is None:
            location_col = _pick_existing_column(df.columns, LOCATION_CANDIDATES)
        if location_col is None:
            raise ValueError(f"Could not find a location column; checked {LOCATION_CANDIDATES}")
        if uid_col is None:
            uid_col = _pick_existing_column(df.columns, UID_CANDIDATES)

        df = _drop_null_datetimes(df, started_at_col).filter(~nw.col(location_col).is_null())
        codes, labels = _factorize_arrow_values(df.get_column(location_col), sort=False)

        if started_at_col is not None:
            timestamps = _timestamp_arrow(df, started_at_col)
            uid_values, indices, ends = _build_indexed_user_ranges(len(df), _uid_arrow(df, uid_col), timestamps)
        else:
            uid_values, ends = _build_presorted_user_ends(len(df), _uid_arrow(df, uid_col))
            indices = pa.array(range(len(df)), type=pa.uint64())

        self._models = NextLocationModels(codes, indices, ends, self.order, self.backoff)
        self._uid_values = uid_values.to_pylist() if uid_values is not None else [None]
        self._labels = labels.to_pylist()
        self._backend = df.implementation
        self._codes = codes
        self._indices = indices
        self._ends = ends
        self._sequences_cache: dict[Hashable, list[int]] | None = None
        self.uid_col = uid_col
        self.location_col = location_col
        self._fitted = True
        return self

    @property
    def _sequences(self) -> dict[Hashable, list[int]]:
        """Each user's whole sequence of location codes, built on first use.

        Only `evaluate` needs it; building it in `fit` would cost more than the rest of the fit.
        """
        cache = self._sequences_cache
        if cache is None:
            end_values = self._ends.to_pylist()
            starts = [0, *end_values[:-1]]
            cache = self._sequences_cache = {
                _hashable(uid): pc.take(self._codes, self._indices.slice(start, end - start)).to_pylist()
                for uid, start, end in zip(self._uid_values, starts, end_values, strict=True)
            }
        return cache

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("call fit() before predict()/predict_proba()/evaluate()")

    def predict_proba(self, top_k: int = 1) -> IntoDataFrame:
        """Predict each fitted user's next location(s) from their own training history's tail.

        1. Take the last ``order`` locations of every user.
        2. Look them up in the models in Rust, backing off to shorter contexts when allowed.
        3. Replace the codes by location ids, one row per candidate.

        Parameters
        ----------
        top_k : int, optional
            Number of ranked candidates to return per user. Default ``1``.

        Returns
        -------
        DataFrame
            One row per ``(uid, rank)``: columns ``[uid_col, "rank",
            location_col, "probability"]`` (no ``uid_col`` when the input had none), ``rank`` starting at 1,
            in the same backend `fit` was given. A user with fewer than
            ``top_k`` observed candidates contributes fewer rows.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.models import NextLocationPredictor
        >>> visits = pd.DataFrame({
        ...     "user_id": ["ann"] * 5,
        ...     "location_id": ["home", "work", "home", "work", "home"],
        ... })

        >>> ranked = NextLocationPredictor().fit(visits).predict_proba(top_k=2)
        >>> ranked[["rank", "location_id", "probability"]].values.tolist()
        [[1, 'work', 1.0]]
        """
        self._require_fitted()
        context_codes, context_starts, context_ends = _batched_tail_contexts(
            self._codes, self._indices, self._ends, self.order
        )

        codes, probabilities, starts, ends = self._models.predict_batch(
            context_codes, context_starts, context_ends, top_k
        )

        out_uid: list[Hashable] = []
        out_rank: list[int] = []
        out_label: list[Hashable] = []
        out_probability: list[float] = []
        code_values = codes.to_pylist()
        probability_values = probabilities.to_pylist()
        start_values = starts.to_pylist()
        end_values = ends.to_pylist()
        for i, uid in enumerate(self._uid_values):
            start, end = start_values[i], end_values[i]
            ranked = zip(code_values[start:end], probability_values[start:end])
            for rank, (code, probability) in enumerate(ranked, start=1):
                out_rank.append(rank)
                out_label.append(self._labels[code])
                out_probability.append(float(probability))
                if self.uid_col is not None:
                    out_uid.append(uid)

        result: dict[str, list] = {}
        if self.uid_col is not None:
            result[self.uid_col] = out_uid
        result["rank"] = out_rank
        result[self.location_col] = out_label
        result["probability"] = out_probability
        return nw.from_dict(result, backend=self._backend).to_native()

    def predict(self, top_k: int = 1) -> IntoDataFrame:
        """Predict each fitted user's single most likely next location.

        Parameters
        ----------
        top_k : int, optional
            Has no effect on the result, which holds the top candidate only. Default ``1``.

        Returns
        -------
        DataFrame
            One row per user: columns ``[uid_col, location_col]`` holding
            the top-ranked prediction, in the same backend `fit` was
            given (use `predict_proba` for ranked
            candidates/probabilities).

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.models import NextLocationPredictor
        >>> visits = pd.DataFrame({
        ...     "user_id": ["ann"] * 5,
        ...     "location_id": ["home", "work", "home", "work", "home"],
        ... })

        >>> NextLocationPredictor().fit(visits).predict().values.tolist()
        [['ann', 'work']]
        """
        proba = _from_native(self.predict_proba(top_k=max(top_k, 1)))
        return proba.filter(nw.col("rank") == 1).drop("rank", "probability").to_native()

    def evaluate(self, top_k: int = 1, n_holdout: int = 1) -> float:
        """Holdout-last-``n_holdout`` accuracy over the data given to `fit`.

        For each user with more than ``n_holdout`` observations, walks
        forward through the held-out tail one step at a time (`_count_hits`): at each step,
        fits a model on every prior observation (train portion plus any
        already-revealed holdout steps, never the true value being
        predicted) and checks whether the true next location is among the
        top-``top_k`` predictions. Accuracy is averaged over every
        (user, step) pair across every user and step.

        It evaluates against `fit`'s own input rather than a separate held-out dataframe, since one location
        sequence per user is what the `Staypoints`/`Locations` pipeline produces.

        Parameters
        ----------
        top_k : int, optional
            Number of ranked candidates checked per prediction. Default ``1``.
        n_holdout : int, optional
            Number of most-recent observations per user to hold out and
            evaluate against. Users with ``len(sequence) <= n_holdout`` are
            skipped. Default ``1``.

        Returns
        -------
        float
            Fraction of (user, holdout step) pairs where the true next
            location was among the top-``top_k`` predictions. ``NaN`` if no
            user has enough observations to evaluate.

        Raises
        ------
        RuntimeError
            If `fit` has not been called.
        ValueError
            If ``n_holdout`` is less than 1.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.models import NextLocationPredictor
        >>> visits = pd.DataFrame({
        ...     "user_id": ["ann"] * 5,
        ...     "location_id": ["home", "work", "home", "work", "home"],
        ... })

        >>> NextLocationPredictor().fit(visits).evaluate(n_holdout=2)
        1.0
        """
        self._require_fitted()
        if n_holdout < 1:
            raise ValueError("n_holdout must be >= 1")

        eligible = [uid for uid in self._uid_values if len(self._sequences[_hashable(uid)]) > n_holdout]
        if not eligible:
            return float("nan")
        sequences = [self._sequences[_hashable(uid)] for uid in eligible]
        hits = sum(self._count_hits(sequences, n_holdout - step, top_k) for step in range(n_holdout))
        return hits / (len(eligible) * n_holdout)

    def _count_hits(self, sequences: list[list[int]], held_out: int, top_k: int) -> int:
        """Predict the first of the last ``held_out`` entries of every sequence, and count the right ones.

        1. Fit fresh models on everything before that entry.
        2. Predict from the last ``order`` training codes.

        Parameters
        ----------
        sequences : list of list of int
            Location codes per user, each longer than ``held_out``.
        held_out : int
            Entries still unrevealed at this step.
        top_k : int
            Candidates checked per user.

        Returns
        -------
        int
            Number of users whose true next location is among the candidates.
        """
        train = [sequence[:-held_out] for sequence in sequences]
        flat_codes = pa.array([code for sequence in train for code in sequence], type=pa.uint32())
        indices = pa.array(range(len(flat_codes)), type=pa.uint64())
        train_ends = pa.array(np.cumsum([len(sequence) for sequence in train]), type=pa.uint64())
        models = NextLocationModels(flat_codes, indices, train_ends, self.order, self.backoff)

        codes, _probabilities, starts, ends = models.predict_batch(
            *_batched_tail_contexts(flat_codes, indices, train_ends, self.order), top_k
        )
        code_values = codes.to_pylist()
        return sum(
            sequence[-held_out] in code_values[start:end]
            for sequence, start, end in zip(sequences, starts.to_pylist(), ends.to_pylist())
        )
