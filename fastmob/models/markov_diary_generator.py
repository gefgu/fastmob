from __future__ import annotations

import datetime
import secrets
from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob import _core
from fastmob.constants import DATETIME, UID
from fastmob.utils._common import _as_arrow, _from_native, _merge_signed_zeros

from ._validation import epoch_seconds

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame


class MarkovDiaryGenerator:
    """Markov diary learner and generator: when a person is at home or away, hour by hour.

    A *Mobility Diary Learner* (MDL) learns hourly temporal mobility patterns from
    real individual trajectories and then synthesises new *mobility diaries* [PS2018].
    A diary :math:`D(t)` is a sequence of *abstract locations* (``0`` = home,
    ``1, 2, …`` = non-home destinations in decreasing visitation-frequency order)
    at hourly resolution.

    The learner translates each individual's trajectory into an abstract time series
    and builds a Markov chain :math:`MD(t)` whose states are a time slot of the day (24 with the default
    hourly slots) :math:`\\times` 2 typicality values (1 = at the typical/home location, 0 = away).
    Transition probabilities are estimated by counting state-to-state transitions
    across all individuals.

    A fitted ``MarkovDiaryGenerator`` can be passed to `Ditras` or
    `STS_epr` to drive their temporal pattern.

    Parameters
    ----------
    name : str, optional
        Human-readable label for this instance. The default is ``"Markov diary"``.
    granularity_minutes : int, optional
        Temporal resolution of a diary slot, in minutes. Must be a positive
        divisor of 1440. The default is ``60`` (hourly, 24 slots/day);
        ``15`` gives 96 slots/day and ``5`` gives 288 slots/day.

    Attributes
    ----------
    name : str
        Human-readable label of this instance.

    Notes
    -----
    `fit` accepts any eager dataframe with the columns ``uid``, ``datetime`` and a location column.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.models import MarkovDiaryGenerator
    >>> # Normally you would pass a real trajectory TrajDataFrame here.
    >>> # This example uses an unfitted generator (home-only diary).
    >>> mdg = MarkovDiaryGenerator()
    >>> diary = mdg.generate(72, pd.Timestamp("2020-01-01 00:00:00"), random_state=0)
    >>> diary.to_pydict()
    {'datetime': [datetime.datetime(2020, 1, 1, 0, 0)], 'abstract_location': [0]}

    References
    ----------
    .. [PS2018] Pappalardo, L. & Simini, F. (2018). Data-driven generation of
       spatio-temporal routines in human mobility. *Data Mining and Knowledge
       Discovery*, 32, 787–829.

    See Also
    --------
    Ditras, STS_epr
    """

    def __init__(self, name: str = "Markov diary", granularity_minutes: int = 60) -> None:
        if granularity_minutes <= 0 or granularity_minutes != int(granularity_minutes) or 1440 % granularity_minutes:
            raise ValueError("granularity_minutes must be a positive divisor of 1440")
        # Cumulative transition matrix, row-major over the (2 * slots per day) states; None until `fit`.
        self._cdf_matrix_flat: pa.Array | None = None
        self._name = name
        self._slots_per_day = 1440 // int(granularity_minutes)

    @property
    def name(self) -> str:
        return self._name

    def fit(self, traj: IntoDataFrame | BaseDataFrame, n_individuals: int, lid: str = "location") -> None:
        """Learn the Markov mobility diary from real trajectories.

        1. Check the columns and turn users and locations into integer codes.
        2. In Rust (``fastmob-core/src/models/markov_diary.rs``), turn each user's visits into one location rank
           per time slot: 0 for the user's most visited location (home).
        3. Count the transitions between (slot of the day, at home or away) states and normalize them.

        Parameters
        ----------
        traj : dataframe or TrajDataFrame
            Mobility trajectories with the columns ``uid``, ``datetime`` and ``lid``, without nulls.
        n_individuals : int
            Number of users to train on, taken in order of first appearance.
        lid : str, optional
            Name of the column containing the location cluster identifier. The
            default is ``"location"``.

        Raises
        ------
        ValueError
            If ``n_individuals`` is negative, a column is missing, or one of them holds nulls.

        Notes
        -----
        Call before passing this instance to `Ditras` or `STS_epr`.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.models import MarkovDiaryGenerator
        >>> visits = pd.DataFrame({
        ...     "uid": [1] * 4,
        ...     "datetime": pd.date_range("2020-01-01", periods=4, freq="6h"),
        ...     "location": ["home", "work", "gym", "home"],
        ... })
        >>> diary = MarkovDiaryGenerator()
        >>> diary.fit(visits, n_individuals=1)
        >>> diary.generate(48, pd.Timestamp("2020-01-01"), random_state=0).column_names
        ['datetime', 'abstract_location']
        """
        if n_individuals < 0:
            raise ValueError("n_individuals must be greater than or equal to zero")

        frame = _from_native(getattr(traj, "df", traj))
        missing = [column for column in (UID, DATETIME, lid) if column not in frame.columns]
        if missing:
            raise ValueError(f"trajectory is missing required columns: {missing}")

        frame = _merge_signed_zeros(frame, UID, lid)  # as strings, -0.0 and 0.0 would be two ids
        uid_values = _as_arrow(frame.get_column(UID).cast(nw.String))
        location_values = _as_arrow(frame.get_column(lid).cast(nw.String))
        timestamps = _as_arrow(frame.get_column(DATETIME).cast(nw.Datetime("ns")))
        if uid_values.null_count:
            raise ValueError(f"trajectory column {UID!r} must not contain null values")
        if timestamps.null_count:
            raise ValueError(f"trajectory column {DATETIME!r} must not contain null values")
        if location_values.null_count:
            raise ValueError(f"trajectory column {lid!r} must not contain null values")

        uid_codes = pc.cast(pc.dictionary_encode(uid_values).indices, pa.int64())
        location_codes = pc.cast(pc.dictionary_encode(location_values).indices, pa.int64())
        timestamps_ns = pc.cast(timestamps, pa.int64())
        self._cdf_matrix_flat = _core.markov_diary_fit_from_arrow(
            uid_codes,
            timestamps_ns,
            location_codes,
            int(n_individuals),
            self._slots_per_day,
        )

    def generate(self, diary_length: int, start_date: datetime.datetime, random_state: int | None = None) -> pa.Table:
        """Generate a synthetic mobility diary.

        Samples a sequence of abstract locations, one per time slot, from the fitted Markov chain
        and returns a compact representation where consecutive identical locations
        are collapsed to a single row.

        Parameters
        ----------
        diary_length : int
            Length of the diary in time slots (equal to hours when
            ``granularity_minutes=60``; e.g. 96 slots = one day at 15-min
            granularity).
        start_date : pandas.Timestamp or datetime
            Starting timestamp for the diary. A naive one is read as UTC.
        random_state : int or None, optional
            Random seed for reproducibility. The default is ``None``.

        Returns
        -------
        pyarrow.Table
            - ``datetime``: timestamp of each location change.
            - ``abstract_location``: ``0`` = home, ``1, 2, …`` = the non-home locations of the diary.

        Notes
        -----
        If `fit` has not been called, a trivial diary is generated where the
        agent stays at home (``abstract_location == 0``) for the entire period.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob.models import MarkovDiaryGenerator
        >>> diary = MarkovDiaryGenerator().generate(24, pd.Timestamp("2020-01-01"), random_state=0)
        >>> diary["abstract_location"].to_pylist()
        [0]
        """
        # An unfitted generator passes None, for which Rust builds a stay-at-home chain.
        seed = int(random_state) if random_state is not None else secrets.randbits(31)
        start_ts = epoch_seconds(start_date)
        ts_arr, locs_arr, starts, ends = _core.markov_diary_batch_generate_arrow(
            self._cdf_matrix_flat, diary_length, start_ts, 1, seed, self._slots_per_day
        )
        start, end = starts[0], ends[0]
        timestamps = pa.array(
            [
                datetime.datetime.fromtimestamp(t, tz=datetime.timezone.utc).replace(tzinfo=None)
                for t in pa.array(ts_arr).slice(start, end - start).to_pylist()
            ],
            type=pa.timestamp("s"),
        )
        return pa.table({DATETIME: timestamps, "abstract_location": pa.array(locs_arr).slice(start, end - start)})
