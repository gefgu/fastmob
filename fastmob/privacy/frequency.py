"""Privacy risk when the attacker knows places and how much each was visited."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._engine import assess_risk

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
        ``location_id_col``. Not supported with ``force_instances``. The ids must be H3 cell indexes: this attack
        makes the Rust kernel panic on others.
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
        ``location_id_col``. Not supported with ``force_instances``. The ids must be H3 cell indexes: this attack
        makes the Rust kernel panic on others.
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
        ``location_id_col``. Not supported with ``force_instances``. The ids must be H3 cell indexes: this attack
        makes the Rust kernel panic on others.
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
        ``location_id_col``. Not supported with ``force_instances``. The ids must be H3 cell indexes: this attack
        makes the Rust kernel panic on others.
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
    lat_col: str | None = None,
    lng_col: str | None = None,
    uid_col: str | None = None,
    h3_resolution: int = 12,
    locations: Locations | None = None,
    location_id_col: str = "location_id",
) -> IntoDataFrame:
    """Assess re-identification risk from two places of each person, the least visited ones (despite the name).

    The attacker knows the two places a person visited **least** often (one if they only visited one), and looks for
    the users whose two least visited places include them. Places with equal counts are ordered by the latitude,
    then longitude, of their H3 cell centre.

    The name suggests the two most visited places (home and work), but this is what the attack of scikit-mobility
    computes, and it is kept so that the results match.

    The risk is relative to the other users in ``traj``: with few users almost any knowledge identifies a person.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend, with latitude and longitude columns. Without a user column the
        whole table is one user, reported as ``uid`` 1 with risk 1.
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
        ``location_id_col``. Not supported with ``force_instances``. The ids must be H3 cell indexes: this attack
        makes the Rust kernel panic on others.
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
    >>> from fastmob.privacy import home_work_risk
    >>> visits = {"a": [0.0] * 3 + [1.0] * 2 + [2.0], "b": [1.0] * 2 + [2.0], "c": [0.0] * 3 + [1.0] * 2}
    >>> traj = pd.DataFrame([(u, lat, 0.0) for u, lats in visits.items() for lat in lats], columns=["uid", "lat", "lng"])
    >>> home_work_risk(traj)["risk"].tolist()  # "a" shares its two rarest places with "b", not with "c"
    [0.5, 0.5, 1.0]
    """
    return assess_risk(
        traj,
        1,
        attack="home_work",
        targets=targets,
        force_instances=force_instances,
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
