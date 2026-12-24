"""Models of human mobility; most follow the scikit-mobility API.

- Trajectory generators: `EPR`, `DensityEPR`, `SpatialEPR` and `Ditras` (``epr.py``) move independent agents;
  `GeoSim` (``geosim.py``) and `STS_epr` (``sts_epr.py``) add a friendship graph between them.
- `MarkovDiaryGenerator` learns when people are at home or away, for `Ditras` and `STS_epr`.
- Flow models between places: `Gravity` (which can also be fitted to observed flows) and `Radiation`.
- `NextLocationPredictor` predicts the next location of a user.

The places are a global ``Locations`` catalogue. The simulations themselves run in Rust
(``fastmob-core/src/models/``); ``_outputs.py`` turns their arrays back into dataframes.
"""

from .epr import EPR, DensityEPR, Ditras, SpatialEPR
from .geosim import GeoSim
from .gravity import Gravity, ci
from .markov_diary_generator import MarkovDiaryGenerator
from .next_location import NextLocationPredictor
from .radiation import Radiation
from .sts_epr import STS_epr

__all__ = [
    "EPR",
    "DensityEPR",
    "Ditras",
    "GeoSim",
    "Gravity",
    "MarkovDiaryGenerator",
    "NextLocationPredictor",
    "Radiation",
    "STS_epr",
    "SpatialEPR",
    "ci",
]
