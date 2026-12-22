"""Privacy risk when the attacker knows places and how much each was visited."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._engine import assess_risk
from ._home_work import home_work_table

if TYPE_CHECKING:
    from collections.abc import Hashable

    from narwhals.typing import IntoDataFrame

    from fastmob.core.base import BaseDataFrame
    from fastmob.core.locations_dataframe import Locations


def unique_location_risk(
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
    """Assess re-identification risk from each user's distinct locations.

    The attacker knows ``knowledge_length`` distinct places a person visited, and looks for the users who visited
    all of them. This differs from `fastmob.privacy.location_risk`, where the same place can be known more than
    once. For ``knowledge_length=1`` the two give the same risk.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude columns. Without a user column the
        whole table is one user, reported as ``uid`` 1 with risk 1.
    knowledge_length : int
        How many distinct places the attacker knows. At least 1; users with fewer are assessed with all.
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
    >>> from fastmob.privacy import unique_location_risk
    >>> unique_location_risk(traj, 2)["risk"].tolist()  # both visited the same two places
    [0.5, 0.5]
    """
    return assess_risk(
        traj,
        knowledge_length,
        attack="unique_location",
        targets=targets,
        force_instances=force_instances,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


def location_frequency_risk(
    traj: IntoDataFrame | BaseDataFrame,
    knowledge_length: int,
    *,
    tolerance: float = 0.0,
    targets: list[Hashable] | IntoDataFrame | None = None,
    force_instances: bool = False,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Assess re-identification risk from locations and their visit counts.

    The attacker knows ``knowledge_length`` places and how many times the person visited each.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude columns. Without a user column the
        whole table is one user, reported as ``uid`` 1 with risk 1.
    knowledge_length : int
        How many places, with their visit counts, the attacker knows. At least 1; users with fewer are assessed with
        all.
    tolerance : float, optional
        Relative error, 0 to 1, allowed on the known visit count: a user matches when it lies within this fraction
        of their own visit count. Default 0 (exact).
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
    >>> from fastmob.privacy import location_frequency_risk
    >>> location_frequency_risk(traj, 1)["risk"].tolist()
    [1.0, 1.0]
    """
    return assess_risk(
        traj,
        knowledge_length,
        attack="frequency",
        tolerance=tolerance,
        targets=targets,
        force_instances=force_instances,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


def location_probability_risk(
    traj: IntoDataFrame | BaseDataFrame,
    knowledge_length: int,
    *,
    tolerance: float = 0.0,
    targets: list[Hashable] | IntoDataFrame | None = None,
    force_instances: bool = False,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Assess re-identification risk from locations and visit probabilities.

    The attacker knows ``knowledge_length`` places and the probability of each: the visits to that place divided by
    all the person's visits.

    With ``force_instances=True`` the ``prob`` column of this function holds that visit probability of each place,
    not the probability of re-identifying the person.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude columns. Without a user column the
        whole table is one user, reported as ``uid`` 1 with risk 1.
    knowledge_length : int
        How many places, with their probabilities, the attacker knows. At least 1; users with fewer are assessed
        with all.
    tolerance : float, optional
        Relative error, 0 to 1, allowed on the known probability: a user matches when it lies within this fraction
        of their own probability. Default 0 (exact).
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
    >>> from fastmob.privacy import location_probability_risk
    >>> location_probability_risk(traj, 1)["risk"].tolist()
    [1.0, 1.0]
    """
    return assess_risk(
        traj,
        knowledge_length,
        attack="probability",
        tolerance=tolerance,
        targets=targets,
        force_instances=force_instances,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


def location_proportion_risk(
    traj: IntoDataFrame | BaseDataFrame,
    knowledge_length: int,
    *,
    tolerance: float = 0.0,
    targets: list[Hashable] | IntoDataFrame | None = None,
    force_instances: bool = False,
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Assess re-identification risk from locations and their relative visit frequencies.

    The attacker knows ``knowledge_length`` places and, for each, its visits as a proportion of the visits to the
    most visited of the known places (not of the person's overall top place). With ``knowledge_length=1`` the
    proportion is therefore always 1. A candidate's proportions are computed over the same places.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude columns. Without a user column the
        whole table is one user, reported as ``uid`` 1 with risk 1.
    knowledge_length : int
        How many places, with their proportions, the attacker knows. At least 1; users with fewer are assessed with
        all.
    tolerance : float, optional
        Relative error, 0 to 1, allowed on the known proportion: a user matches when it lies within this fraction of
        their own proportion. Default 0 (exact).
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
    >>> from fastmob.privacy import location_proportion_risk
    >>> location_proportion_risk(traj, 2)["risk"].tolist()  # 2:1 visits against 1:1
    [1.0, 1.0]
    """
    return assess_risk(
        traj,
        knowledge_length,
        attack="proportion",
        tolerance=tolerance,
        targets=targets,
        force_instances=force_instances,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


def home_work_risk(
    traj: IntoDataFrame | BaseDataFrame,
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
    """Assess re-identification risk from a person's home and work places.

    The attacker knows each person's home and work, and looks for the users with the same home **and** the same work:
    a user who sleeps where another works and works where the other sleeps is not a match.

    Home and work are detected as `fastmob.measures.individual.home_location` and
    `fastmob.measures.individual.work_location` do, over places (H3 cells or your own locations) instead of raw
    coordinates: home is the most visited place between 22:00 and 07:00, work the most visited place between 08:00
    and 18:00 from Monday to Friday, both in local clock time. A person without datetimes, or without a record in
    either window, gets their two most visited places instead, the first as home and the second as work. Places with
    equal counts are ordered by the latitude, then longitude, of their H3 cell centre. A person with only one place
    has it as both home and work.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    This is not the home-work attack of scikit-mobility, which takes the two least visited places of each person and
    ignores their order.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude columns. Without a user column the
        whole table is one user, reported as ``uid`` 1 with risk 1.
    targets : list or dataframe, optional
        Users to assess, as a list of ids or a dataframe with the user column; None assesses every user. Every user
        of ``traj`` can still be confused with them.
    force_instances : bool, optional
        Return the two places the attacker knows about each person instead of one risk per user. Default False.
    datetime_col : str, optional
        Datetime column; auto-detected when None. Without one every person gets their two most visited places. A row
        with a null datetime is dropped with a warning, unless none of that person's rows has a datetime.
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
        divided by the number of users with the same home and work.
        With ``force_instances=True``, two rows per user: the latitude and longitude columns (centre of the place's
        H3 cell), the user column, ``instance`` (always 1), ``instance_elem`` (1 for home, 2 for work) and ``prob``
        (the risk).
        Users without a row that has coordinates are left out. The dataframe type is the input's.

    Raises
    ------
    ValueError
        For an out-of-range resolution, or a column, location id or catalogue that cannot be used.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.privacy import home_work_risk
    >>> night, day = "2024-01-08 02:00", "2024-01-08 10:00"
    >>> traj = pd.DataFrame(
    ...     {
    ...         "uid": ["a", "a", "b", "b", "c", "c"],
    ...         "datetime": pd.to_datetime([night, day] * 3),
    ...         "lat": [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    ...         "lng": [0.0] * 6,
    ...     }
    ... )
    >>> home_work_risk(traj)["risk"].tolist()  # "c" lives where "a" and "b" work
    [0.5, 0.5, 1.0]
    """
    return home_work_table(
        traj,
        targets=targets,
        force_instances=force_instances,
        datetime_col=datetime_col,
        lat_col=lat_col,
        lng_col=lng_col,
        uid_col=uid_col,
        h3_resolution=h3_resolution,
        locations=locations,
        location_id_col=location_id_col,
    )


__all__ = [
    "home_work_risk",
    "location_frequency_risk",
    "location_probability_risk",
    "location_proportion_risk",
    "unique_location_risk",
]
