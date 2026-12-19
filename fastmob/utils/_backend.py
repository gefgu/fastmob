"""Backend-agnostic DataFrame construction helpers built on Narwhals."""

from __future__ import annotations

from importlib import import_module
from typing import Any

import narwhals as nw
import pyarrow as pa

from ._arrow import _as_arrow


def require_optional(module_name: str, extra: str):
    """Import an optional dependency or give its fastmob installation hint."""
    try:
        return import_module(module_name)
    except ImportError as exc:
        raise ImportError(f"{module_name} is required: pip install fastmob[{extra}]") from exc


def _empty_like(nw_df: nw.DataFrame, columns: list[str]) -> Any:
    """Build an empty native DataFrame using the same backend as ``nw_df``."""
    return nw.from_dict({col: [] for col in columns}, backend=nw_df.implementation).to_native()


def _narwhals_safe_value(values: Any) -> Any:
    """Downgrade a raw (non-list) Arrow array to NumPy so narwhals can build any backend from it.

    ``nw.from_dict`` doesn't accept a bare ``pyarrow.Array`` as a column value for every
    backend (e.g. pandas) -- only list-typed Arrow arrays (grouped per-user results) are passed
    through untouched, since those are already handled as list columns downstream.
    """
    try:
        is_list_array = str(values.type).startswith("list<")
    except Exception:  # noqa: BLE001
        is_list_array = False
    if hasattr(values, "__arrow_c_array__") and hasattr(values, "to_numpy") and not is_list_array:
        try:
            return values.to_numpy(zero_copy_only=False)
        except TypeError:
            return values.to_numpy()
    return values


def _to_native(values_dict: dict[str, Any], df: nw.DataFrame) -> Any:
    """Build a backend-matching result dataframe from a column dict."""
    arrays = {name: _as_arrow(values) for name, values in values_dict.items()}
    return nw.from_arrow(pa.table(arrays), backend=df.implementation).to_native()
