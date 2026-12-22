"""Turn the speed limits and access restrictions of an Overture segment into a speed and a direction.

Both are lists of rules that may cover only part of a segment (``between``, in fractions of its length), so
they are read for one piece at a time.
"""

from __future__ import annotations

from typing import TypedDict

from fastmob.constants import DEFAULT_SPEED_KMH_BY_CLASS

from ._tables import _Direction

_MPH_TO_KMH = 1.609344
_NON_CAR_MODES = {"foot", "bicycle", "pedestrian"}
_FOOT_MODES = ("foot", "pedestrian")


class _MaxSpeed(TypedDict, total=False):
    value: float | None
    unit: str | None


class _SpeedLimit(TypedDict, total=False):
    """One Overture ``speed_limits`` rule."""

    max_speed: _MaxSpeed | None
    between: list[float] | None


class _Condition(TypedDict, total=False):
    """When an access rule applies; ``mode`` lists travel modes such as ``"car"`` or ``"foot"``."""

    heading: str | None
    mode: list[str] | None
    during: object
    using: object
    vehicle: object
    recognized: object


class _AccessRestriction(TypedDict, total=False):
    """One Overture ``access_restrictions`` rule."""

    access_type: str | None
    between: list[float] | None
    when: _Condition | None


def _is_missing_or_empty(value: object) -> bool:
    """True for None, NaN and empty lists, the ways a missing list column can arrive."""
    if value is None:
        return True
    if not isinstance(value, (list, tuple)):
        return True  # a scalar missing-value sentinel such as NaN, which is truthy
    return len(value) == 0


def _speed_kmh_for_pair(
    speed_limits: list[_SpeedLimit] | None,
    road_class: str,
    from_at: float,
    to_at: float,
    default_by_class: dict[str, float] | None = None,
) -> float:
    """Return the speed limit of a segment piece in km/h.

    1. Without speed limits, use the default of the road class.
    2. Use the first limit whose ``between`` range holds the middle of the piece.
    3. Otherwise use the first limit that covers the whole segment.
    4. Otherwise use the default of the road class.

    Parameters
    ----------
    speed_limits : list of dict or None
        Overture ``speed_limits`` of the segment.
    road_class : str
        Overture class of the segment.
    from_at : float
        Start of the piece, as a fraction of the segment.
    to_at : float
        End of the piece.
    default_by_class : dict of str to float, optional
        Default speeds. A class it does not list gets its ``"residential"`` speed.

    Returns
    -------
    float
        Speed in km/h.

    Examples
    --------
    >>> limits = [{"max_speed": {"value": 30, "unit": "mph"}}]
    >>> round(_speed_kmh_for_pair(limits, "primary", 0.0, 1.0), 2)
    48.28
    >>> _speed_kmh_for_pair(None, "primary", 0.0, 1.0)
    70.0
    """
    table = default_by_class or DEFAULT_SPEED_KMH_BY_CLASS
    default = table.get(road_class, table.get("residential", DEFAULT_SPEED_KMH_BY_CLASS["residential"]))
    if _is_missing_or_empty(speed_limits):
        return default

    mid = (from_at + to_at) / 2.0
    whole_segment_kmh: float | None = None
    for entry in speed_limits:
        max_speed = entry.get("max_speed") if entry else None
        if not max_speed or max_speed.get("value") is None:
            continue
        value = float(max_speed["value"])
        unit = (max_speed.get("unit") or "km/h").lower()
        kmh = value * _MPH_TO_KMH if unit == "mph" else value
        between = entry.get("between")
        if between and len(between) == 2:
            lo, hi = float(between[0]), float(between[1])
            if lo <= mid <= hi:
                return kmh
        elif whole_segment_kmh is None:
            whole_segment_kmh = kmh
    return whole_segment_kmh if whole_segment_kmh is not None else default


def _direction_for_pair(access_restrictions: list[_AccessRestriction] | None) -> _Direction | None:
    """Return the directions a car may drive a segment.

    1. Look at the ``denied`` restrictions, skipping those that only apply to people on foot or on a bicycle.
    2. A restriction with a heading closes that heading; one without closes both.

    Parameters
    ----------
    access_restrictions : list of dict or None
        Overture ``access_restrictions`` of the segment.

    Returns
    -------
    str or None
        ``"both"``, ``"forward"`` or ``"backward"``; None when the segment is closed to cars.

    Examples
    --------
    >>> _direction_for_pair([{"access_type": "denied", "when": {"heading": "backward"}}])
    'forward'
    >>> _direction_for_pair([{"access_type": "denied"}]) is None
    True
    """
    denied_forward = False
    denied_backward = False
    if _is_missing_or_empty(access_restrictions):
        access_restrictions = []
    for entry in access_restrictions:
        if not entry or entry.get("access_type") != "denied":
            continue
        when = entry.get("when") or {}
        mode = when.get("mode")
        if mode and all(str(m).lower() in _NON_CAR_MODES for m in mode):
            continue  # foot/bicycle-only restriction, irrelevant to car routing
        heading = when.get("heading")
        if heading == "forward":
            denied_forward = True
        elif heading == "backward":
            denied_backward = True
        elif heading is None:
            denied_forward = True
            denied_backward = True
    if denied_forward and denied_backward:
        return None
    if denied_forward:
        return "backward"
    if denied_backward:
        return "forward"
    return "both"


def _walk_direction(
    access_restrictions: list[_AccessRestriction] | None, from_at: float, to_at: float
) -> _Direction | None:
    """Return the directions a pedestrian may walk a segment piece.

    For each heading:

    1. Collect the parts of the piece where walking is denied, and where it is explicitly allowed.
       Conditional rules (time, use, vehicle, recognised user) are ignored, and so is a heading restriction
       that names no mode, which is a car one-way.
    2. The heading is open when the allowances cover every denied part.

    Parameters
    ----------
    access_restrictions : list of dict or None
        Overture ``access_restrictions`` of the segment.
    from_at : float
        Start of the piece, as a fraction of the segment.
    to_at : float
        End of the piece.

    Returns
    -------
    str or None
        ``"both"``, ``"forward"`` or ``"backward"``; None when the piece is closed to pedestrians.

    Examples
    --------
    >>> deny = [{"access_type": "denied", "when": {"mode": ["foot"], "heading": "forward"}}]
    >>> _walk_direction(deny, 0.0, 1.0)
    'backward'
    """
    available = []
    for heading in ("forward", "backward"):
        denials = []
        allowances = []
        for entry in access_restrictions or []:
            if not entry:
                continue
            when = entry.get("when") or {}
            if when.get("heading") not in (None, heading):
                continue
            if any(when.get(key) for key in ("during", "using", "vehicle", "recognized")):
                continue
            modes = {str(mode).lower() for mode in (when.get("mode") or [])}
            foot = bool(modes.intersection(_FOOT_MODES))
            start, end = entry.get("between") or (0.0, 1.0)
            start, end = max(start, from_at), min(end, to_at)
            if start >= end:
                continue
            access = entry.get("access_type")
            car_one_way = not modes and when.get("heading") is not None
            if access == "denied" and (foot or (not modes and not car_one_way)):
                denials.append((start, end))
            elif access in ("allowed", "designated") and foot:
                allowances.append((start, end))

        # Adjacent allowances can jointly cover a denied interval. Any
        # uncovered overlap closes the connector piece in this heading.
        allowances.sort()
        for start, end in denials:
            covered_until = start
            for allowed_start, allowed_end in allowances:
                if allowed_start > covered_until:
                    break
                covered_until = max(covered_until, allowed_end)
            if covered_until < end:
                break
        else:
            available.append(heading)
    return "both" if len(available) == 2 else next(iter(available), None)
