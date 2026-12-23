# Release notes

!!! tip "Latest release: v0.3.4 (2026-10-28)"

    `pip install -U fastmob`. No breaking changes in this release. Pin
    `fastmob==X.Y.Z` for reproducible research.

| Version | Highlights |
| --- | --- |
| [v0.3.4](v0.3.4.md)<br><small>2026-10-28</small> | Fixes a wrong [`common_part_of_commuters_distance`](../reference/measures/evaluation.md) result, `load_geolife` caching and `interpolate_at` with pandas time indexes; 18 runnable Learn notebooks, a chart gallery and the full `fastmob-vis` reference. |
| [v0.3.3](v0.3.3.md)<br><small>2026-10-27</small> | [`load_geolife` and `load_brightkite`](../reference/data.md) download just the part of a public dataset you ask for. |
| [v0.3.2](v0.3.2.md)<br><small>2026-09-19</small> | Stable `fastmob.vis` facade; `fastmob[vis]` pins a compatible `fastmob-vis` 0.1.x. |
| [v0.3.1](v0.3.1.md)<br><small>2026-09-18</small> | Docs only: contributing guide and GeoLife benchmark story. |
| [v0.3.0](v0.3.0.md)<br><small>2026-09-18</small> | [Spatiotemporal visitation comparison](../reference/measures/evaluation.md) scales to 100M-row inputs; contact-network analysis shares one set of kernels. |
| [v0.2.2](v0.2.2.md)<br><small>2026-09-09</small> | Better staypoint detection; packaging improvements. |
| [v0.2.1](v0.2.1.md)<br><small>2026-08-25</small> | Optimized stay-location detection and GeoLife loading; Fastkit-Mobility dataframes accepted by every public API. |
| [v0.2.0](v0.2.0.md)<br><small>2026-08-23</small> | [Trajectory hierarchy](../reference/data-structures.md), new [preprocessing](../reference/preprocessing.md) algorithms, [models](../reference/models.md), and network and social analysis. |
| [v0.1.0 to v0.1.3](v0.1.0.md)<br><small>2026-07-16 to 07-21</small> | Initial public release followed by maintenance releases ([v0.1.1](v0.1.1.md), [v0.1.2](v0.1.2.md), [v0.1.3](v0.1.3.md)). |

## Unreleased

Several functions gave wrong results without saying so. Fixing them changes what you get back, so check this list
before upgrading. Needs `fastmob-core` 0.4.0.

**Rows with missing values**

- A row with a null datetime is skipped, with a warning.
- A row with a null or NaN coordinate is skipped, with a warning, by `number_of_visits`, the measures of places
  and visits, and `cluster`, the same way on every backend.
- `join_with_pois` and `join_with_pois_by_category` give a point without coordinates a null POI and distance.
- `mean_area_volume` and `build_stvd` leave out visits without an area.
- `predict_transport_mode` gives a tripleg without a speed a null `mode`.
- `cdr_to_visitation_df` and `cdr_to_trips_df` skip rows without a coordinate, with a warning.
- `latlng_to_h3` gives such a row a null cell on pandas too, not `2**64 - 1`. A pandas column of H3 cells that
  holds a null, from it or from `generate_global_locations`, has the nullable `UInt64` type: the float column it
  used to become rounded every cell to another one.
- `snap_locations_to_graph` gives a point without coordinates node `-1` on every backend.
- A stay without an end is dropped, with a warning, by `compute_profiles` and when
  `intermittance_and_degree_of_return` expands stays. `compute_profiles` used to count it in some metrics, and raised
  `ArrowInvalid: overflow` on Arrow-backed pandas. `create_activity_flag` flags a stay without a start or an end as null on every backend.

**Time zones**

- Time-zone-aware pandas datetimes are read in every zone, including those such as `America/New_York`.
- Elapsed times, gaps and the order of rows are computed on instants, so a daylight saving change no longer alters
  them; days and hours are still those of the local clock.
- `segment_by_temporal` and `visits_per_time_unit` no longer raise across a clock change, including one that skips
  or repeats midnight. A day, week, month or year is one period of the local calendar: pandas used to cut months and
  years in UTC, and Polars split a day whose midnight came twice.
- Arrow-backed pandas datetimes with a time zone are read on the local clock, not in UTC.
- Polars and PyArrow datetimes with a time zone are read on the local clock too. They were read in UTC, so
  `home_location`, `work_location`, `max_distance_from_home`, `mean_area_volume`, `visits_per_time_unit` by day or
  week, `cdr_to_visitation_df` and `intermittance_and_degree_of_return` with a cold start or imputed gaps can give
  other results. `filter`, `compress`, `cluster` and `visits_per_time_unit` now return the zone and time unit they
  were given instead of naive UTC microseconds.

**Column types**

- `fastmob` now needs `narwhals` 2.16 or newer. Older versions read a time-zone-aware, Arrow-backed pandas column
  as a time of day in some zones, such as `America/New_York`, so results that depend on local time were wrong.
- Polars datetime columns that hold strings are parsed; waiting times and other results were null or empty.
- On pandas, an integer POI or event id next to a point with no match has the nullable `Int64` or `UInt64` type,
  so no id is rounded.
- On Polars and PyArrow, the columns added by `join_with_events`, `join_with_pois` and
  `join_with_pois_by_category` have the type of the POI or event column, even when nothing matches.
- `compute_profiles` and `generate_triplegs` accept Polars `Enum` ids.
- The `baseline` cold start of `intermittance_and_degree_of_return` and `exploration_profiling` accepts Polars
  `Categorical` and `Enum` user ids.
- UUID user ids of PyArrow tables work, and come back as UUIDs.
- Decimal user ids work, as do the large and fixed-size binary ids that `daily_motifs` failed on.
- Dictionary columns of decimal or fixed-size binary ids work too.
- Struct and list user ids work on Polars and PyArrow, also in `compare_to` and the clustering of trajectory
  shapes. They used to fail with an Arrow error. On PyArrow, results sorted by such an id are sorted by its text.
  Inside such an id, every NaN is the same value and `-0.0` equals `0.0`.
- With a Polars dataframe, older Polars releases cannot join some of these columns: struct and list ids need
  Polars 1.27 or newer, and decimal ids 1.33 or newer. Fixed-size `Array` ids work on 1.39, and not fully on
  1.33. Sliced struct and `Array` columns with nulls are read correctly.
- `location_time_risk` parses datetime strings.
- `mean_area_volume`, `build_stvd`, `daily_motifs` and `TrajDataFrame` built from a dictionary with other column
  names work with PyArrow 14, the oldest version `fastmob` declares.
- Stays and a `Locations` catalogue can come from different dataframe libraries.
- `load_dataset(..., drop_columns=True)` works for the trajectory datasets instead of raising `TypeError`.
- `string_view` and `binary_view` columns no longer crash the process. They are read, and returned, as
  `large_string` and `large_binary`.
- On pandas 2 without copy-on-write, writing into a returned frame no longer changes the frame you passed in. The
  columns a function did not compute are now copied, which makes `segment_by_speed` and similar functions slower.

**Different results**

- Visits with the same timestamp keep their input order on Polars too. Before, `trajectory_entropy`,
  `trajectory_predictability`, `activity_transition_matrix`, `compute_profiles` and `sort_by_uid_and_datetime` could
  order them differently from one library to another.
- `common_part_of_commuters_distance` leaves a null distance out, as it does a NaN.
- `work_location` counts Friday as a working day.
- `home_location`, and the functions built on it, read a night window with `start_night < end_night` as a
  same-day window (1 to 5 is 01:00 to 05:00); equal hours raise `ValueError`.
- `home_work_risk` attacks each person's detected home and work instead of their two least visited places.
- The privacy risk functions assess a user whose id is NaN, as the other measures count it; they used to leave
  that user out.
- `diversity` reads each user's visits in time order.
- `daily_motifs` no longer merges large location ids; `carry_over_previous_night=True` starts a day where the
  previous one ended.
- `intermittance_and_degree_of_return` with `impute_gaps=True` counts every imputed day in the baseline cold
  start.
- `information_gain` counts a zero observation as 0 instead of returning NaN.
- `trajectory_to_trips` keeps the user column, as the first one.
- `simplify` with `chan_chin`, `imai_iri` or `max_distance` stays within its tolerance, so it can keep more
  points. `max_distance` no longer matches MovingPandas, which can exceed it.
- `STS_epr` follows the `granularity_minutes` of its diary generator.
- `interpolate` with `method="cubic_spline"` inserts different points: it applied only half of each curve's
  curvature, which left a kink at every input point.
- Float user ids `-0.0` and `0.0` are one user everywhere.
- `real_entropy`, `trajectory_entropy`, `trajectory_predictability` and the entropy in `compute_profiles` follow
  the Kontoyiannis estimator. A repeat could overlap the place it was counted at and the last visit was never read.
  Most values rise by a few percent. scikit-mobility differs only where a repeat reaches the end of a sequence.
- The generation models read a naive `datetime` as UTC.
- `GeoSim` draws move times and move choices separately, so a `random_state` gives a different result than before.

**Errors instead of silent fallbacks**

- An unknown `gravity_type`, `cold_start_strategy` or `day_filter`, and `k < 1`, raise `ValueError`.
- Asking a wrapper to rename a column the data does not have, or onto a name another column already has, raises
  `ValueError`; so does giving one column two roles. The rename onto a taken name was silently ignored.
- A `starting_locations` entry that is not a row of the locations raises `ValueError` in the generation models.
  Negative and too large values started from the first or last location.
- `intermittance_and_degree_of_return` and `exploration_profiling` name the missing column when there is no user
  column, and empty input gives an empty result or says how many users are needed, on every library.
- `fit_values_to_truncated_powerlaw` accepts a strided NumPy array such as `values[::2]`.
- `build_rail_graph` reuses saved files only for the request that built them; files saved by earlier versions are
  fetched again.

**Faster**

- Input that is already grouped by user and in time order is read in place by more functions, without sorting or
  building an index first.
- Faster too: the measures of places and visits, the entropy measures, `smooth`, `interpolate`, `simplify`,
  `cluster`, map matching (it now searches road segments through a spatial index), and Gravity fitting and sampling.
- Less data is copied between Python and Rust. Waiting times on sorted data are about 30% faster, mean square
  displacement on unsorted data about 35%, and several measures on unsorted data 10 to 17%.
- Slower: on some small inputs, location frequency, frequency and recency rank, number of locations and the
  individual mobility network take up to about 3 ms per million rows longer, part of it the new checks for
  missing values.
- Distance-distribution fits, their profile intervals and tests search in Rust: about 1.5 to 12 times faster.
  Results can differ by about one part in a million. Where the likelihood is flat, as it can be for small samples,
  parameters can differ more while fitting equally well.

**Visitation law**

- `fit_visitation_law` fits in Rust, with the same results.

**Internal**

- 28 functions of the private `fastmob._core` module that the package no longer called were removed, and the
  unused helper `fastmob.utils._arrow_io.table_from_pylist`.

## Upgrade policy

- Fastkit-Mobility is pre-1.0: a minor version bump (0.x to 0.y) may change behavior.
- Breaking changes and migrations are called out on the matching release page.
- `fastmob[vis]` installs a `fastmob-vis` release from the compatible 0.1.x line.
- Pin `fastmob==X.Y.Z` for reproducible research.

Upgrade trouble? [Open an issue](https://github.com/gefgu/fastmob/issues) or see all [GitHub releases](https://github.com/gefgu/fastmob/releases).
