# Resources

Datasets, packages, community and background reading for Fastkit-Mobility.

<div class="feature-grid">
<a class="feature-card" href="https://pypi.org/project/fastmob/">
<img class="feature-card__icon" src="../assets/images/icons/icon-package.svg" alt="">
<h3>PyPI →</h3>
<p><code>pip install fastmob</code></p>
</a>
<a class="feature-card" href="https://github.com/Fastkit-Mobility/fastmob">
<img class="feature-card__icon" src="../assets/images/icons/icon-code.svg" alt="">
<h3>Source code →</h3>
<p>Rust kernels, Python API and tests.</p>
</a>
<a class="feature-card" href="https://github.com/Fastkit-Mobility/fastmob/issues">
<img class="feature-card__icon" src="../assets/images/icons/icon-shield.svg" alt="">
<h3>Get help →</h3>
<p>Report bugs and ask questions.</p>
</a>
</div>

## Datasets

<div class="figure">
<picture>
<source media="(max-width: 600px)" srcset="../assets/images/resources/resources-datasets-vertical.png">
<img src="../assets/images/resources/resources-datasets.png" alt="Brightkite check-ins scattered over the world map next to GeoLife GPS traces forming the ring roads of Beijing.">
</picture>
</div>

- **[Brightkite](https://snap.stanford.edu/data/loc-brightkite.html)**: about 4.7M location check-ins from a social network (the benchmarks use the first 4M). The workload for the [benchmarks](../features/benchmarks.md).
- **[GeoLife](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/)**: GPS trajectories of 182 users in Beijing. Read it with `load_geolife_trajectories`; used in the [stay-point notebook](../learn/notebooks/stay-point-detection-geolife.md).
- **Foursquare NYC and others**: datasets from scikit-mobility, available through `load_dataset`. See the [data reference](../reference/data.md).

Check each dataset's own page for its license and terms of use before redistributing it.

## Background reading

- [scikit-mobility](https://scikit-mobility.github.io/scikit-mobility/): the library whose measure API Fastkit-Mobility follows.
- [trackintel](https://trackintel.readthedocs.io/): the staypoint, tripleg, trip and tour hierarchy that inspired Fastkit-Mobility's.
- [Narwhals](https://narwhals-dev.github.io/narwhals/): the dataframe-agnostic layer that lets Fastkit-Mobility accept pandas and Polars.

### Papers

- Santos, Viana, Pappalardo, Silva. [*Fastkit-Mobility: A High-Performance, DataFrame-Agnostic Library for Mobility Analysis.*](https://inria.hal.science/hal-05755990) NetMob 2026 (the paper to cite for this library).
- Pappalardo, Simini, Barlacchi, Pellungrini. *scikit-mobility: A Python Library for the Analysis, Generation, and Risk Assessment of Mobility Data.* Journal of Statistical Software, 2022.
- Martin, Hong, Raubal and others. *Trackintel: An open-source Python library for human mobility analysis.* Computers, Environment and Urban Systems, 2023.
- Cho, Myers, Leskovec. *Friendship and mobility: user movement in location-based social networks.* KDD 2011 (the Brightkite data).
- Zheng, Zhang, Xie, Ma. *Mining interesting locations and travel sequences from GPS trajectories.* WWW 2009 (the GeoLife data).

### Blog walkthroughs

Longer, code-level explanations by the author, with the figures used in these docs:

- [Why fastkit-mobility is so much faster than scikit-mobility?](https://gustavohsantos.com/blog/why-fastkit-mobility-is-so-much-faster/): how a pandas measure spends its time, and how arrays and row ranges avoid it. See [How Fastkit-Mobility is fast](../features/optimizations.md).
- [Why is Fastkit-Mobility so much faster than movingpandas?](https://gustavohsantos.com/blog/why-fastkit-mobility-is-so-much-faster-than-movingpandas/): trajectory segmentation compared line by line. See [Cleaning and segmentation](../learn/clean-and-segment.md).
- [How to find friendships in the city?](https://gustavohsantos.com/blog/how-to-find-friendships-in-the-city/): RECAST on 100,000 people. See [Social ties from co-presence](../learn/recast-friendships.md).

Blog posts were written against fastmob 0.3.4. Where a post and these docs differ, the docs are current.

## Terms used in these docs

Ordered along the hierarchy from raw fixes to tours.

<div class="figure figure--hierarchy">
<picture>
<source media="(max-width: 600px)" srcset="../assets/images/home/mobility-hierarchy-vertical.svg">
<img src="../assets/images/home/mobility-hierarchy.svg" alt="Positionfixes produce Staypoints and Triplegs, which combine into Trips and then Tours; Staypoints cluster into Locations, which tours return to.">
</picture>
</div>

| Class | Meaning |
| --- | --- |
| [`TrajDataFrame`](../reference/data-structures/traj-dataframe.md) | **Trajectory**: timestamped positions of one or many users |
| [`Positionfixes`](../reference/data-structures/positionfixes.md) | **Position fix**: one timestamped latitude/longitude observation |
| [`Staypoints`](../reference/data-structures/staypoints.md) | **Staypoint**: a period spent within a small spatial area |
| [`Locations`](../reference/data-structures/locations.md) | **Location**: a recurring place formed by clustering staypoints |
| [`Triplegs`](../reference/data-structures/triplegs.md) | **Tripleg**: movement between two stays |
| [`Trips`](../reference/data-structures/trips.md) | **Trip**: triplegs merged between two activity stays |
| [`Tours`](../reference/data-structures/tours.md) | **Tour**: consecutive trips that return to the same place |
| [`FlowDataFrame`](../reference/data-structures/flow-dataframe.md) | **OD flow**: a count or value from an origin to a destination |

!!! tip "Citing Fastkit-Mobility"

    See [Cite Fastkit-Mobility](../about/index.md#cite-fastkit-mobility) for a BibTeX entry.
