from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoDataFrame

from fastmob._core import uncorrelated_entropy_indexed, uncorrelated_entropy_presorted
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _detect_trajectory_columns,
    _skip_missing_coordinates,
)
from fastmob.utils._user_ranges import _run_in_place_or_indexed, _uid_arrow

from ._shared import _to_user_frame


def uncorrelated_entropy(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    normalize: bool = False,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
) -> IntoDataFrame:
    """Return the uncorrelated entropy of mobility for each user.

    Uncorrelated entropy is the Shannon entropy over the distribution of
    visit probabilities across distinct locations:

    \\[
    S_\\mathrm{unc} = -\\sum_i p_i \\log_2(p_i)
    \\]

    where \\(p_i\\) is the fraction of visits to location \\(i\\) out of the
    user's total visits.  A location is a unique exact ``(lat, lng)`` pair.

    1. Resolves the column names, casts the coordinates to ``Float64`` and groups the rows by
       user. Rows with a missing (null or NaN) coordinate are skipped, with a warning.
    2. In Rust, counts the visits to each location, skipping rows without a valid coordinate,
       and takes the entropy of their shares. Rows already grouped are read in place
       (``uncorrelated_entropy_presorted``), others through an index
       (``uncorrelated_entropy_indexed``). A user with one location, or none, gets 0.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory data in any eager Narwhals backend, with datetime, latitude and longitude
        columns. Without a user-ID column the whole frame is one individual.
    normalize : bool, optional
        When True, divide the entropy by \\(\\log_2(n_\\mathrm{distinct})\\) so it lies in
        ``[0, 1]``. Default False.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User-ID column; auto-detected when None.

    Returns
    -------
    dataframe
        One row per user with columns ``[uid_col, "uncorrelated_entropy"]`` (without the uid
        column for a single individual), in the input's backend.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob import uncorrelated_entropy
    >>> traj = pd.DataFrame({
    ...     "uid": [1, 1, 1, 1],
    ...     "datetime": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
    ...     "lat": [0.0, 1.0, 0.0, 1.0],
    ...     "lng": [0.0, 1.0, 0.0, 1.0],
    ... })
    >>> print(uncorrelated_entropy(traj).to_string(index=False))
     uid  uncorrelated_entropy
       1                   1.0

    References
    ----------
    - [EP2009] Eagle, N. & Pentland, A. S. (2009) Eigenbehaviors: identifying structure in routine. Behavioral Ecology and Sociobiology 63(7), 1057-1066, https://link.springer.com/article/10.1007/s00265-009-0830-6
    - [SQBB2010] Song, C., Qu, Z., Blumm, N. & Barabasi, A. L. (2010) Limits of Predictability in Human Mobility. Science 327(5968), 1018-1021, https://science.sciencemag.org/content/327/5968/1018
    - [PVGSPG2016] Pappalardo, L., Vanhoof, M., Gabrielli, L., Smoreda, Z., Pedreschi, D. & Giannotti, F. (2016) An analytical framework to nowcast well-being using mobile phone data. International Journal of Data Science and Analytics 2(75), 75-92, https://link.springer.com/article/10.1007/s41060-016-0013-2

    See Also
    --------
    random_entropy : Maximum possible entropy assuming uniform visitation.
    real_entropy : Entropy that captures temporal order and frequency of visits.
    """
    df = nw.from_native(unwrap_native(traj), eager_only=True)
    df, _, lat_col, lng_col, uid_col = _detect_trajectory_columns(
        df,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        cast_float_coordinates=True,
        source=traj,
    )
    df = _skip_missing_coordinates(df, lat_col, lng_col)

    lats = _as_arrow(df.get_column(lat_col))
    lngs = _as_arrow(df.get_column(lng_col))
    # Order-independent, and both kernels skip invalid points, so grouping is all the in-place one asks for.
    uid_values, entropies = _run_in_place_or_indexed(
        len(df),
        _uid_arrow(df, uid_col),
        None,
        lambda ends: uncorrelated_entropy_presorted(lats, lngs, ends, normalize),
        lambda indices, ends: uncorrelated_entropy_indexed(lats, lngs, indices, ends, normalize),
    )
    entropies = _as_arrow(entropies)

    return _to_user_frame(df, uid_col, uid_values, {"uncorrelated_entropy": entropies})
