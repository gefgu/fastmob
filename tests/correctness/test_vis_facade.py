"""`fastmob.vis` re-exports the optional `fastmob_vis` package."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

import pytest


def _import_facade(monkeypatch):
    monkeypatch.delitem(sys.modules, "fastmob.vis", raising=False)
    try:
        return importlib.import_module("fastmob.vis")
    finally:
        sys.modules.pop("fastmob.vis", None)


def test_the_facade_exports_what_the_package_provides(monkeypatch) -> None:
    package = ModuleType("fastmob_vis")
    motifs = ModuleType("fastmob_vis.motifs")
    names = ["PALETTES", "Chart", "EChartsFigure", "bar", "boxplot", "ecdf", "get_resource_bundle", "heatmap", "map"]
    for name in [*names, "scatter"]:
        setattr(package, name, object())
    motifs.LITERATURE_MOTIF_PERCENTAGES, motifs.LITERATURE_TO_FASTMOB_MOTIF_ID = object(), object()
    monkeypatch.setitem(sys.modules, "fastmob_vis", package)
    monkeypatch.setitem(sys.modules, "fastmob_vis.motifs", motifs)

    facade = _import_facade(monkeypatch)

    for name in facade.__all__:
        assert getattr(facade, name) is getattr(motifs if name.startswith("LITERATURE") else package, name)


def test_without_the_package_the_import_says_how_to_install_it(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "fastmob_vis", None)

    with pytest.raises(ImportError, match=r"fastmob\[vis\]"):
        _import_facade(monkeypatch)
