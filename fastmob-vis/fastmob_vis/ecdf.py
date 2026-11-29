from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._core import build_ecdf_option_json, compute_ecdf
from .brand import FONT_MONO, FONT_SANS, FONT_SERIF
from .common import norm_width, resolve_palette, thin_points
from .figure import EChartsFigure

SERIES_ROLES = ["observed", "synthetic", "syn2", "syn3", "baseline"]
DASH_PATTERNS: dict[str, list[int] | None] = {
    "observed": None,
    "synthetic": [6, 4],
    "syn2": [4, 4],
    "syn3": [2, 4],
    "baseline": [1, 5],
}


def _as_float_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).ravel()
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return array


def _build_series_inputs(
    label_points: list[tuple[str, list]],
    p: dict,
) -> list[tuple[str, list, str, list[int] | None]]:
    result = []
    for i, (name, points) in enumerate(label_points):
        role = SERIES_ROLES[min(i, len(SERIES_ROLES) - 1)]
        color = p[role]
        dash = DASH_PATTERNS[role]
        result.append((name, points, color, dash))
    return result


def _plot_ecdf(
    left: Any,
    right: Any,
    labels: Sequence[str],
    title: str,
    palette: str | dict,
    cdf_cutoff: float,
    x_label: str,
    x_unit: str,
    width: int | str,
    bundle_libs: bool,
    display: str,
) -> EChartsFigure:
    if len(labels) != 2:
        raise ValueError("labels must contain exactly two strings")

    p = resolve_palette(palette)
    left_arr = _as_float_array(left, "left")
    right_arr = _as_float_array(right, "right")
    left_points = thin_points(compute_ecdf(left_arr, cdf_cutoff))
    right_points = thin_points(compute_ecdf(right_arr, cdf_cutoff))
    x_name = f"{x_label.upper()} · {x_unit.upper()}" if x_unit else x_label.upper()

    series_inputs = _build_series_inputs([(str(labels[0]), left_points), (str(labels[1]), right_points)], p)
    option_json = build_ecdf_option_json(
        series_inputs,
        title,
        x_name,
        x_unit,
        x_label,
        p["bg"],
        p["axis"],
        p["grid"],
        FONT_SANS,
        FONT_SERIF,
        FONT_MONO,
    )
    return EChartsFigure(
        json.loads(option_json),
        background=p["bg"],
        width=norm_width(width),
        bundle_libs=bundle_libs,
        display=display,
    )


def plot_jump_lengths_ecdf(
    left: Any,
    right: Any,
    labels: Sequence[str] = ("A", "B"),
    title: str = "Jump length ECDF",
    palette: str | dict = "warm",
    cdf_cutoff: float = 0.98,
    x_label: str = "jump length",
    x_unit: str = "km",
    width: int | str = 600,
    *,
    bundle_libs: bool = True,
    display: str = "html",
) -> EChartsFigure:
    """Compare two sets of jump lengths with ECDF curves.

    Both arrays are drawn as empirical cumulative distribution functions on the same axes, the first solid and the second dashed. Use it to compare an observed result with a simulated one. Arrays are not sorted or cleaned beyond dropping nothing: pass finite numbers.

    Parameters
    ----------
    left : array-like
        The two sets of jump lengths.
    right : array-like
        The two sets of jump lengths.
    labels : sequence of two str, optional
        Series names. Default ``("A", "B")``.
    title : str, optional
        Chart title.
    cdf_cutoff : float, optional
        Cumulative probability at which each curve stops. Default 0.98.
    x_label : str, optional
        X-axis label.
    x_unit : str, optional
        Unit shown on the axis and tooltip (default ``"km"``).
    palette : str or dict, optional
        Name of a built-in palette (``"warm"``, ``"ink"``, ``"terracotta"``, ``"forest"``) or a mapping with the same keys as `PALETTES`. Default ``"warm"``.
    width : int or str, optional
        Chart width: an integer in pixels or a CSS length such as ``"100%"``.
    bundle_libs : bool, optional
        Embed the ECharts (and, for maps, Leaflet) JavaScript in the chart. Pass False when the page already loads it, for example with `get_resource_bundle`. Default True.
    display : {"html", "svg"}, optional
        How a notebook shows the chart: ``"html"`` is interactive, ``"svg"`` is a static picture that also renders where JavaScript is not run, such as this documentation. Default ``"html"``.

    Returns
    -------
    EChartsFigure
        The ECDF figure.

    Raises
    ------
    ValueError
        If ``labels`` does not have two entries.

    See Also
    --------
    fastmob.vis.ecdf : The dataframe-based ECDF.
    """
    return _plot_ecdf(left, right, labels, title, palette, cdf_cutoff, x_label, x_unit, width, bundle_libs, display)


def plot_visits_frequency_ecdf(
    left: Any,
    right: Any,
    labels: Sequence[str] = ("A", "B"),
    title: str = "Visits frequency ECDF",
    palette: str | dict = "warm",
    cdf_cutoff: float = 0.98,
    x_label: str = "number of visits",
    x_unit: str = "",
    width: int | str = 600,
    *,
    bundle_libs: bool = True,
    display: str = "html",
) -> EChartsFigure:
    """Compare two sets of visit counts with ECDF curves.

    Both arrays are drawn as empirical cumulative distribution functions on the same axes, the first solid and the second dashed. Use it to compare an observed result with a simulated one. Arrays are not sorted or cleaned beyond dropping nothing: pass finite numbers.

    Parameters
    ----------
    left : array-like
        The two sets of visit counts.
    right : array-like
        The two sets of visit counts.
    labels : sequence of two str, optional
        Series names. Default ``("A", "B")``.
    title : str, optional
        Chart title.
    cdf_cutoff : float, optional
        Cumulative probability at which each curve stops. Default 0.98.
    x_label : str, optional
        X-axis label.
    x_unit : str, optional
        Unit shown on the axis and tooltip.
    palette : str or dict, optional
        Name of a built-in palette (``"warm"``, ``"ink"``, ``"terracotta"``, ``"forest"``) or a mapping with the same keys as `PALETTES`. Default ``"warm"``.
    width : int or str, optional
        Chart width: an integer in pixels or a CSS length such as ``"100%"``.
    bundle_libs : bool, optional
        Embed the ECharts (and, for maps, Leaflet) JavaScript in the chart. Pass False when the page already loads it, for example with `get_resource_bundle`. Default True.
    display : {"html", "svg"}, optional
        How a notebook shows the chart: ``"html"`` is interactive, ``"svg"`` is a static picture that also renders where JavaScript is not run, such as this documentation. Default ``"html"``.

    Returns
    -------
    EChartsFigure
        The ECDF figure.

    Raises
    ------
    ValueError
        If ``labels`` does not have two entries.

    See Also
    --------
    fastmob.vis.ecdf : The dataframe-based ECDF.
    """
    return _plot_ecdf(left, right, labels, title, palette, cdf_cutoff, x_label, x_unit, width, bundle_libs, display)


def plot_radius_of_gyration_ecdf(
    left: Any,
    right: Any,
    labels: Sequence[str] = ("A", "B"),
    title: str = "Radius of gyration ECDF",
    palette: str | dict = "warm",
    cdf_cutoff: float = 0.98,
    x_label: str = "radius of gyration",
    x_unit: str = "km",
    width: int | str = 600,
    *,
    bundle_libs: bool = True,
    display: str = "html",
) -> EChartsFigure:
    """Compare two sets of radii of gyration with ECDF curves.

    Both arrays are drawn as empirical cumulative distribution functions on the same axes, the first solid and the second dashed. Use it to compare an observed result with a simulated one. Arrays are not sorted or cleaned beyond dropping nothing: pass finite numbers.

    Parameters
    ----------
    left : array-like
        The two sets of radii of gyration.
    right : array-like
        The two sets of radii of gyration.
    labels : sequence of two str, optional
        Series names. Default ``("A", "B")``.
    title : str, optional
        Chart title.
    cdf_cutoff : float, optional
        Cumulative probability at which each curve stops. Default 0.98.
    x_label : str, optional
        X-axis label.
    x_unit : str, optional
        Unit shown on the axis and tooltip (default ``"km"``).
    palette : str or dict, optional
        Name of a built-in palette (``"warm"``, ``"ink"``, ``"terracotta"``, ``"forest"``) or a mapping with the same keys as `PALETTES`. Default ``"warm"``.
    width : int or str, optional
        Chart width: an integer in pixels or a CSS length such as ``"100%"``.
    bundle_libs : bool, optional
        Embed the ECharts (and, for maps, Leaflet) JavaScript in the chart. Pass False when the page already loads it, for example with `get_resource_bundle`. Default True.
    display : {"html", "svg"}, optional
        How a notebook shows the chart: ``"html"`` is interactive, ``"svg"`` is a static picture that also renders where JavaScript is not run, such as this documentation. Default ``"html"``.

    Returns
    -------
    EChartsFigure
        The ECDF figure.

    Raises
    ------
    ValueError
        If ``labels`` does not have two entries.

    See Also
    --------
    fastmob.vis.ecdf : The dataframe-based ECDF.
    """
    return _plot_ecdf(left, right, labels, title, palette, cdf_cutoff, x_label, x_unit, width, bundle_libs, display)


def plot_trip_duration_ecdf(
    left: Any,
    right: Any,
    labels: Sequence[str] = ("A", "B"),
    title: str = "Trip duration ECDF",
    palette: str | dict = "warm",
    cdf_cutoff: float = 0.98,
    x_label: str = "trip duration",
    x_unit: str = "min",
    width: int | str = 600,
    *,
    bundle_libs: bool = True,
    display: str = "html",
) -> EChartsFigure:
    """Compare two sets of trip durations with ECDF curves.

    Both arrays are drawn as empirical cumulative distribution functions on the same axes, the first solid and the second dashed. Use it to compare an observed result with a simulated one. Arrays are not sorted or cleaned beyond dropping nothing: pass finite numbers.

    Parameters
    ----------
    left : array-like
        The two sets of trip durations.
    right : array-like
        The two sets of trip durations.
    labels : sequence of two str, optional
        Series names. Default ``("A", "B")``.
    title : str, optional
        Chart title.
    cdf_cutoff : float, optional
        Cumulative probability at which each curve stops. Default 0.98.
    x_label : str, optional
        X-axis label.
    x_unit : str, optional
        Unit shown on the axis and tooltip (default ``"min"``).
    palette : str or dict, optional
        Name of a built-in palette (``"warm"``, ``"ink"``, ``"terracotta"``, ``"forest"``) or a mapping with the same keys as `PALETTES`. Default ``"warm"``.
    width : int or str, optional
        Chart width: an integer in pixels or a CSS length such as ``"100%"``.
    bundle_libs : bool, optional
        Embed the ECharts (and, for maps, Leaflet) JavaScript in the chart. Pass False when the page already loads it, for example with `get_resource_bundle`. Default True.
    display : {"html", "svg"}, optional
        How a notebook shows the chart: ``"html"`` is interactive, ``"svg"`` is a static picture that also renders where JavaScript is not run, such as this documentation. Default ``"html"``.

    Returns
    -------
    EChartsFigure
        The ECDF figure.

    Raises
    ------
    ValueError
        If ``labels`` does not have two entries.

    See Also
    --------
    fastmob.vis.ecdf : The dataframe-based ECDF.
    """
    return _plot_ecdf(left, right, labels, title, palette, cdf_cutoff, x_label, x_unit, width, bundle_libs, display)


def plot_dwell_time_ecdf(
    left: Any,
    right: Any,
    labels: Sequence[str] = ("A", "B"),
    title: str = "Dwell time ECDF",
    palette: str | dict = "warm",
    cdf_cutoff: float = 0.98,
    x_label: str = "dwell time",
    x_unit: str = "min",
    width: int | str = 600,
    *,
    bundle_libs: bool = True,
    display: str = "html",
) -> EChartsFigure:
    """Compare two sets of dwell times with ECDF curves.

    Both arrays are drawn as empirical cumulative distribution functions on the same axes, the first solid and the second dashed. Use it to compare an observed result with a simulated one. Arrays are not sorted or cleaned beyond dropping nothing: pass finite numbers.

    Parameters
    ----------
    left : array-like
        The two sets of dwell times.
    right : array-like
        The two sets of dwell times.
    labels : sequence of two str, optional
        Series names. Default ``("A", "B")``.
    title : str, optional
        Chart title.
    cdf_cutoff : float, optional
        Cumulative probability at which each curve stops. Default 0.98.
    x_label : str, optional
        X-axis label.
    x_unit : str, optional
        Unit shown on the axis and tooltip (default ``"min"``).
    palette : str or dict, optional
        Name of a built-in palette (``"warm"``, ``"ink"``, ``"terracotta"``, ``"forest"``) or a mapping with the same keys as `PALETTES`. Default ``"warm"``.
    width : int or str, optional
        Chart width: an integer in pixels or a CSS length such as ``"100%"``.
    bundle_libs : bool, optional
        Embed the ECharts (and, for maps, Leaflet) JavaScript in the chart. Pass False when the page already loads it, for example with `get_resource_bundle`. Default True.
    display : {"html", "svg"}, optional
        How a notebook shows the chart: ``"html"`` is interactive, ``"svg"`` is a static picture that also renders where JavaScript is not run, such as this documentation. Default ``"html"``.

    Returns
    -------
    EChartsFigure
        The ECDF figure.

    Raises
    ------
    ValueError
        If ``labels`` does not have two entries.

    See Also
    --------
    fastmob.vis.ecdf : The dataframe-based ECDF.
    """
    return _plot_ecdf(left, right, labels, title, palette, cdf_cutoff, x_label, x_unit, width, bundle_libs, display)
