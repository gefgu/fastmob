"""Locations — user-scoped recurring clusters or globally shared places."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob.constants import LNG_CANDIDATES
from fastmob.utils._common import _as_arrow, _in_backend_of, _pick_existing_column, _require_columns

from .base import BaseDataFrame

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from .staypoints_dataframe import Staypoints


@dataclass(frozen=True)
class ModelLocations:
    """A global location catalogue as the spatial generation models read it, built by `Locations.model_input`."""

    locations: Locations
    frame: nw.DataFrame

    @property
    def latitudes(self) -> pa.Array:
        """The centre latitudes as ``float64``."""
        return _as_arrow(self.frame.get_column(self.locations.center_lat_col).cast(nw.Float64))

    @property
    def longitudes(self) -> pa.Array:
        """The centre longitudes as ``float64``."""
        return _as_arrow(self.frame.get_column(self.locations.center_lng_col).cast(nw.Float64))

    def values(self, column: str, *, required: bool = True) -> pa.Array | None:
        """Return a model column as ``float64``.

        Parameters
        ----------
        column : str
            Column of the catalogue.
        required : bool, optional
            Whether a missing column raises a ValueError; otherwise None is returned.

        Returns
        -------
        pyarrow.Array or None
            One value per location.

        Examples
        --------
        >>> relevance = model_locations.values("relevance", required=False)  # doctest: +SKIP
        """
        if column not in self.frame.columns:
            if required:
                raise ValueError(f"Locations is missing required model column {column!r}")
            return None
        return _as_arrow(self.frame.get_column(column).cast(nw.Float64))

    def location_ids(self) -> nw.Series:
        """The location ID of each row."""
        return self.frame.get_column(self.locations.location_id_col)


class Locations(BaseDataFrame):
    """One row per location in either a user or global scope.

    A user-scoped location belongs to one user (its identity is ``(uid, location_id)``); a global one is shared by
    everybody (``location_id`` alone).

    Parameters
    ----------
    df : dataframe
        Source data; any Narwhals-compatible eager backend.
    uid_col : str, optional
        User-ID column name for user-scoped locations. Must be ``None`` for
        global locations.
    scope : {"user", "global"}, optional
        Location identity scope. When omitted it is inferred from ``uid_col``.
    scheme : {"cluster", "h3", "external"}, optional
        Location-ID scheme. User locations default to ``"cluster"`` and
        global locations default to ``"external"``.
    location_id_col : str, optional
        Location ID column name. Default is ``"location_id"``.
    center_lat_col : str, optional
        Latitude column name. Default is ``"center_lat"``.
    center_lng_col : str, optional
        Longitude column name. Default is ``"center_lng"``; if absent,
        ``center_lon``, ``center_longitude``, ``lng``, ``lon``,
        ``longitude``, and ``long`` are tried in that order. Set this to select another
        column explicitly.
    validate : bool, optional
        When True (default), check that required columns are present.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Locations
    >>> places = pd.DataFrame({"location_id": [0, 1], "center_lat": [45.0, 45.1], "center_lng": [7.0, 7.4]})
    >>> locations = Locations(places)
    >>> locations.scope, len(locations)
    ('global', 2)
    """

    def __init__(
        self,
        df: IntoDataFrame,
        uid_col: str | None = None,
        location_id_col: str = "location_id",
        center_lat_col: str = "center_lat",
        center_lng_col: str = "center_lng",
        scope: str | None = None,
        scheme: str | None = None,
        validate: bool = True,
    ) -> None:
        super().__init__(df)
        nw_df = nw.from_native(df, eager_only=True)
        if center_lng_col == "center_lng" and center_lng_col not in nw_df.columns:
            center_lng_col = (
                _pick_existing_column(nw_df.columns, ["center_lon", "center_longitude", *LNG_CANDIDATES])
                or center_lng_col
            )
        self.uid_col = uid_col
        self.location_id_col = location_id_col
        self.center_lat_col = center_lat_col
        self.center_lng_col = center_lng_col
        inferred_scope = "user" if uid_col is not None else "global"
        self.scope = inferred_scope if scope is None else scope
        if self.scope not in {"user", "global"}:
            raise ValueError("Locations scope must be 'user' or 'global'")
        if self.scope == "global" and uid_col is not None:
            raise ValueError("Locations scope='global' requires uid_col=None")
        self.scheme = ("cluster" if self.scope == "user" else "external") if scheme is None else scheme
        if self.scheme not in {"cluster", "h3", "external"}:
            raise ValueError("Locations scheme must be 'cluster', 'h3', or 'external'")

        if validate:
            self._validate(nw_df)

    def _validate(self, nw_df: nw.DataFrame) -> None:
        """Check the columns, the uniqueness of each identity and, for a global catalogue, complete IDs and centres.

        Raises ValueError on the first check that fails.
        """
        _require_columns(nw_df, [self.location_id_col, self.center_lat_col, self.center_lng_col], "Locations")
        user_scoped = self.scope == "user" and self.uid_col is not None
        key_cols = [self.uid_col, self.location_id_col] if user_scoped else [self.location_id_col]
        if len(nw_df.select(key_cols).unique()) != len(nw_df):
            raise ValueError(f"Locations requires unique rows by {key_cols}")
        if self.scope == "global":
            if nw_df.get_column(self.location_id_col).null_count() > 0:
                raise ValueError("Global Locations requires non-null location IDs")
            for column in (self.center_lat_col, self.center_lng_col):
                values = np.asarray(_as_arrow(nw_df.get_column(column).cast(nw.Float64)), dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Global Locations requires finite {column!r} values")

    @classmethod
    def from_tessellation(
        cls,
        tessellation: IntoDataFrame,
        *,
        tile_id_col: str = "tile_id",
        lat_col: str | None = None,
        lng_col: str | None = None,
        geometry_col: str = "geometry",
    ) -> Locations:
        """Convert a legacy tessellation into a global location catalogue.

        Numeric coordinates take precedence over geometry. When they are absent,
        point or polygon geometry is used solely to derive location centres; the
        original geometry column is retained as metadata.

        Parameters
        ----------
        tessellation : dataframe
            Tile table with IDs and centres or geometries.
        tile_id_col : str, optional
            Tile ID column, renamed to ``location_id``.
        lat_col : str, optional
            Centre latitude column; with ``lng_col``, detected among ``lat``/``lng``, ``latitude``/``longitude`` and
            ``lat``/``lon`` when None.
        lng_col : str, optional
            Centre longitude column.
        geometry_col : str, optional
            Geometry column, read when there are no coordinate columns.

        Returns
        -------
        Locations
            Global location catalogue.

        Examples
        --------
        >>> locations = Locations.from_tessellation(tessellation)  # doctest: +SKIP
        """
        df = nw.from_native(getattr(tessellation, "df", tessellation), eager_only=True)
        if tile_id_col not in df.columns:
            raise ValueError(f"tessellation is missing tile ID column {tile_id_col!r}")
        if lat_col is None or lng_col is None:
            for candidate_lat, candidate_lng in (("lat", "lng"), ("latitude", "longitude"), ("lat", "lon")):
                if candidate_lat in df.columns and candidate_lng in df.columns:
                    lat_col, lng_col = candidate_lat, candidate_lng
                    break
        if lat_col is not None and lng_col is not None:
            if lat_col not in df.columns or lng_col not in df.columns:
                raise ValueError("Both lat_col and lng_col must exist in the tessellation")
            converted = df.rename({tile_id_col: "location_id", lat_col: "center_lat", lng_col: "center_lng"})
        elif geometry_col in df.columns:
            geometries = df.get_column(geometry_col).to_list()
            try:
                lats = [float(geometry.centroid.y) for geometry in geometries]
                lngs = [float(geometry.centroid.x) for geometry in geometries]
            except (AttributeError, TypeError) as exc:
                raise ValueError(f"geometry column {geometry_col!r} must contain point-like geometries") from exc
            converted = df.rename({tile_id_col: "location_id"}).with_columns(
                nw.new_series("center_lat", lats, backend=df.implementation),
                nw.new_series("center_lng", lngs, backend=df.implementation),
            )
        else:
            raise ValueError("tessellation must include coordinates or a geometry column")
        return cls(converted.to_native(), scope="global")

    def require_global(self) -> nw.DataFrame:
        """Return validated global locations as a Narwhals eager dataframe.

        Returns
        -------
        narwhals.DataFrame
            The catalogue.

        Raises
        ------
        ValueError
            If this is a user-scoped catalogue.

        Examples
        --------
        >>> frame = global_locations.require_global()  # doctest: +SKIP
        """
        if self.scope != "global":
            raise ValueError("A global Locations catalogue is required for spatial generation models")
        return nw.from_native(self.df, eager_only=True)

    def model_input(self) -> ModelLocations:
        """Return the validated Arrow-ready input used by spatial models.

        Returns
        -------
        ModelLocations
            Typed view exposing Arrow-ready location columns.

        Examples
        --------
        >>> model_locations = global_locations.model_input()  # doctest: +SKIP
        """
        return ModelLocations(self, self.require_global())

    def identify(self, staypoints: IntoDataFrame | Staypoints, method: str = "freq", **kwargs: Any) -> Locations:
        """Label each location as ``"home"``, ``"work"``, or ``"other"``.

        See `fastmob.preprocessing.identify_locations`.

        Parameters
        ----------
        staypoints : dataframe or Staypoints
            Location-assigned visits.
        method : str, optional
            Purpose-identification method. Default is ``"freq"``.
        **kwargs
            Forwarded to the identification function.

        Returns
        -------
        Locations
            User-scoped catalogue with purpose labels.

        Examples
        --------
        >>> labelled = user_locations.identify(assigned_staypoints)  # doctest: +SKIP
        """
        if self.scope != "user":
            raise ValueError("identify is only defined for user-scoped Locations; home/work purposes are user-specific")
        from ..preprocessing import identify_locations

        return identify_locations(self, staypoints, method=method, **kwargs)

    def validate_staypoint_assignments(
        self,
        staypoints: IntoDataFrame,
        *,
        user_id_col: str,
        location_id_col: str,
    ) -> None:
        """Validate non-null staypoint location identities against this catalogue.

        Global catalogues match ``location_id``; user-scoped catalogues match ``(user_id, location_id)``. Runs as
        backend-native distinct/anti joins instead of materializing Python sets.

        Parameters
        ----------
        staypoints : dataframe
            Location-assigned visits.
        user_id_col : str
            User-ID column of ``staypoints``.
        location_id_col : str
            Location-ID column of ``staypoints``.

        Raises
        ------
        ValueError
            If a column is missing or an assigned location is not in the catalogue.

        Examples
        --------
        >>> locations.validate_staypoint_assignments(  # doctest: +SKIP
        ...     staypoints, user_id_col="uid", location_id_col="location_id"
        ... )
        """
        visits = nw.from_native(staypoints, eager_only=True)
        if location_id_col not in visits.columns:
            raise ValueError(f"Staypoints is missing location-ID column {location_id_col!r}")
        catalogue = nw.from_native(self.df, eager_only=True)
        if self.scope == "global":
            visit_keys = visits.select(location_id_col).drop_nulls().unique()
            catalogue_keys = catalogue.select(self.location_id_col).rename({self.location_id_col: location_id_col})
            catalogue_keys = _in_backend_of(catalogue_keys, visit_keys)
            unknown = visit_keys.join(catalogue_keys, on=location_id_col, how="anti")
            if len(unknown) > 0:
                raise ValueError("Staypoints contains location IDs absent from the global Locations catalogue")
            return

        if self.uid_col is None or self.uid_col not in catalogue.columns:
            raise ValueError("User-scoped Locations requires its user-ID column in the catalogue")
        if user_id_col not in visits.columns:
            raise ValueError(f"Staypoints is missing user-ID column {user_id_col!r}")
        visit_keys = visits.select([user_id_col, location_id_col]).drop_nulls().unique()
        catalogue_keys = catalogue.select([self.uid_col, self.location_id_col]).rename(
            {self.uid_col: user_id_col, self.location_id_col: location_id_col}
        )
        catalogue_keys = _in_backend_of(catalogue_keys, visit_keys)
        unknown = visit_keys.join(catalogue_keys, on=[user_id_col, location_id_col], how="anti")
        if len(unknown) > 0:
            raise ValueError("Staypoints contains (user, location) IDs absent from the user-scoped Locations catalogue")
