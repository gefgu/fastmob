"""Privacy risk when the attacker knows visits: places, their order or their time."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._engine import assess_risk

if TYPE_CHECKING:
    from collections.abc import Hashable

    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame
    from fastmob.core.locations_dataframe import Locations


def location_risk(
    traj: IntoDataFrame | BaseDataFrame,
    knowledge_length: int,
    *,
    targets: list[Hashable] | IntoDataFrame | None = None,
    force_instances: bool = False,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Assess re-identification risk from visited locations.

    The attacker knows ``knowledge_length`` visits of a person as places only, and looks for the users who visited
    all of them. The visits are picked from the visit records, so a place visited three times can be known up to
    three times, and a user then has to have visited it that often. Use `fastmob.privacy.unique_location_risk` to
    know distinct places instead.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude columns. Without a user column the
        whole table is one user, reported as ``uid`` 1 with risk 1.
    knowledge_length : int
        How many visits the attacker knows. At least 1; users with fewer are assessed with all.
    targets : list or dataframe, optional
        Users to assess, as a list of ids or a dataframe with the user column; None assesses every user. Every user
        of ``traj`` can still be confused with them.
    force_instances : bool, optional
        Return every knowledge instance instead of one risk per user. Default False.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    h3_resolution : int, optional
        H3 resolution, 0 to 15, that turns coordinates into places. Coarser cells (lower values) make people harder
        to tell apart. Default 12 (cell edges about 10 m). Not used when ``locations`` is given.
    locations : Locations, optional
        A global catalogue of your own places, used instead of H3 cells. ``traj`` must hold their ids in
        ``location_id_col``. Not supported with ``force_instances``.
    location_id_col : str, optional
        Column of ``traj`` with the ids of ``locations``. Default ``"location_id"``.

    Returns
    -------
    DataFrame
        By default one row per user, sorted by user, with the user column (``uid`` if there is none) and ``risk``: 1
        divided by the fewest users compatible with anything the attacker can know about them.
        With ``force_instances=True``, one row per element of every knowledge instance: the latitude and longitude
        columns (centre of the place's H3 cell), the user column, ``instance``, ``instance_elem`` and ``prob``.
        Users without a row that has coordinates are left out. The dataframe type is the input's.

    Examples
    --------
    >>> import pandas as pd
    >>> traj = pd.DataFrame({"uid": ["a", "a", "a", "b", "b"],
    ...                      "lat": [0.0, 0.0, 1.0, 0.0, 1.0], "lng": [0.0] * 5})
    >>> from fastmob.privacy import location_risk
    >>> location_risk(traj, 2)["risk"].tolist()  # only "a" went twice to the same place
    [1.0, 0.5]
    """
    return assess_risk(
        traj,
        knowledge_length,
        attack="location",
        targets=targets,
        force_instances=force_instances,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


def location_sequence_risk(
    traj: IntoDataFrame | BaseDataFrame,
    knowledge_length: int,
    *,
    targets: list[Hashable] | IntoDataFrame | None = None,
    force_instances: bool = False,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Assess re-identification risk from ordered location sequences.

    The attacker knows ``knowledge_length`` places a person visited and the order of the visits. A user matches when
    they visited those places in that order, with any number of other visits in between.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude and datetime columns. Without a user
        column the whole table is one user, reported as ``uid`` 1 with risk 1.
    knowledge_length : int
        How many visits the attacker knows. At least 1; users with fewer are assessed with all.
    targets : list or dataframe, optional
        Users to assess, as a list of ids or a dataframe with the user column; None assesses every user. Every user
        of ``traj`` can still be confused with them.
    force_instances : bool, optional
        Return every knowledge instance instead of one risk per user. Default False.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    h3_resolution : int, optional
        H3 resolution, 0 to 15, that turns coordinates into places. Coarser cells (lower values) make people harder
        to tell apart. Default 12 (cell edges about 10 m). Not used when ``locations`` is given.
    locations : Locations, optional
        A global catalogue of your own places, used instead of H3 cells. ``traj`` must hold their ids in
        ``location_id_col``. Not supported with ``force_instances``.
    location_id_col : str, optional
        Column of ``traj`` with the ids of ``locations``. Default ``"location_id"``.

    Returns
    -------
    DataFrame
        By default one row per user, sorted by user, with the user column (``uid`` if there is none) and ``risk``: 1
        divided by the fewest users compatible with anything the attacker can know about them.
        With ``force_instances=True``, one row per element of every knowledge instance: the latitude and longitude
        columns (centre of the place's H3 cell), the datetime column, the user column, ``instance``,
        ``instance_elem`` and ``prob``.
        Users without a row that has coordinates are left out. The dataframe type is the input's.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.privacy import location_sequence_risk
    >>> traj = pd.DataFrame({"uid": ["a", "a", "b", "b"], "lat": [0.0, 1.0, 1.0, 0.0], "lng": [0.0] * 4,
    ...                      "datetime": pd.date_range("2020-01-01", periods=4, freq="h")})
    >>> location_sequence_risk(traj, 2)["risk"].tolist()  # same places, opposite order
    [1.0, 1.0]
    """
    return assess_risk(
        traj,
        knowledge_length,
        attack="sequence",
        targets=targets,
        force_instances=force_instances,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        require_datetime=True,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


def location_time_risk(
    traj: IntoDataFrame | BaseDataFrame,
    knowledge_length: int,
    *,
    time_precision: str = "Hour",
    targets: list[Hashable] | IntoDataFrame | None = None,
    force_instances: bool = False,
    datetime_col: str | None = None,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Assess re-identification risk from locations and the time of the visit.

    The attacker knows ``knowledge_length`` visits of a person as (place, time) pairs, the time given at
    ``time_precision``. A user matches when they have all of those pairs.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude and datetime columns. Without a user
        column the whole table is one user, reported as ``uid`` 1 with risk 1.
    knowledge_length : int
        How many visits the attacker knows. At least 1; users with fewer are assessed with all.
    time_precision : str, optional
        How precisely the attacker knows the time of a visit: ``"Year"``, ``"Month"``, ``"Day"``, ``"Hour"``
        (default), ``"Minute"`` or ``"Second"``.
    targets : list or dataframe, optional
        Users to assess, as a list of ids or a dataframe with the user column; None assesses every user. Every user
        of ``traj`` can still be confused with them.
    force_instances : bool, optional
        Return every knowledge instance instead of one risk per user. Default False.
    datetime_col : str, optional
        Datetime column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    uid_col : str, optional
        User column; auto-detected when None.
    h3_resolution : int, optional
        H3 resolution, 0 to 15, that turns coordinates into places. Coarser cells (lower values) make people harder
        to tell apart. Default 12 (cell edges about 10 m). Not used when ``locations`` is given.
    locations : Locations, optional
        A global catalogue of your own places, used instead of H3 cells. ``traj`` must hold their ids in
        ``location_id_col``. Not supported with ``force_instances``.
    location_id_col : str, optional
        Column of ``traj`` with the ids of ``locations``. Default ``"location_id"``.

    Returns
    -------
    DataFrame
        By default one row per user, sorted by user, with the user column (``uid`` if there is none) and ``risk``: 1
        divided by the fewest users compatible with anything the attacker can know about them.
        With ``force_instances=True``, one row per element of every knowledge instance: the latitude and longitude
        columns (centre of the place's H3 cell), the datetime column, the user column, ``instance``,
        ``instance_elem`` and ``prob``.
        Users without a row that has coordinates are left out. The dataframe type is the input's.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.privacy import location_time_risk
    >>> traj = pd.DataFrame({"uid": ["a", "b"], "lat": [0.0, 0.0], "lng": [0.0, 0.0],
    ...                      "datetime": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00"])})
    >>> location_time_risk(traj, 1)["risk"].tolist()
    [1.0, 1.0]
    >>> location_time_risk(traj, 1, time_precision="Day")["risk"].tolist()
    [0.5, 0.5]
    """
    return assess_risk(
        traj,
        knowledge_length,
        attack="time",
        targets=targets,
        force_instances=force_instances,
        time_precision=time_precision,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        require_datetime=True,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


__all__ = [
    "location_risk",
    "location_sequence_risk",
    "location_time_risk",
]
