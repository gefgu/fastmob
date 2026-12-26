# Architecture and design limits

**Question.** What happens between my dataframe and the result, which dataframe libraries and coordinates are supported, and what are the limits I should know about?

This page is the short concept version. [How Fastkit-Mobility is fast](../features/optimizations.md) explains the reasons for the speed in more detail.

## Concepts

| Term | Meaning |
| --- | --- |
| Backend | The dataframe library you pass in: pandas, Polars or PyArrow. The result comes back in the same one. |
| Narwhals | The thin layer that lets one code path read any backend without converting the whole table. |
| Arrow | The columnar memory format shared with the Rust core, so no copy is made when a call crosses into it. |
| Core | The parallel Rust library ([fastmob-core](https://github.com/Fastkit-Mobility/fastmob-core)) that holds the kernels. |
| User index | The row range of each person in a table grouped by user and sorted by time. |

<div class="figure">
<img src="../assets/paper/fig-call-path.svg" alt="Six steps from dataframe to result: validate, factorize, user index, Rust kernel, return in the caller's dataframe type.">
</div>
<p class="figure-caption">The six steps of every call. Figure from the Fastkit-Mobility paper.</p>

## Choices that change your results

| Choice | Effect |
| --- | --- |
| Column names | Standard names (`uid`, `datetime`, `lat`, `lng`) are found automatically; otherwise pass the `*_col` arguments. See [Use your own columns and dataframe library](use-custom-columns-and-dataframe-backends.md). |
| Sorted input | A table already grouped by user and sorted by time skips a sort inside every call. |
| Backend | pandas, Polars and PyArrow are supported, and other Narwhals-compatible dataframes where the function allows it. The backend does not change the numbers, only the type of the result. |

## Limits to state in your methods

- Coordinates are geographic: latitude and longitude in degrees (WGS84). Distances are great-circle distances on a sphere of radius 6,371.0088 km, in kilometres. Projected or planar x/y coordinates, such as indoor positioning data, are not supported.
- Time is used as given: most functions drop the time zone and keep the wall-clock time, with no conversion. The exception is RECAST, which groups encounters by UTC calendar day, so convert time-zone-aware data to the zone you want before using it.
- A user whose rows are not time-ordered is regrouped and sorted first. How a function treats rows with missing coordinates or timestamps is stated in its reference entry.

## Related API

[Reference overview](../reference/index.md) · [Data structures](../reference/data-structures.md)

## Next steps

- Run it: [Start with a trajectory](analyze-a-simple-trajectory.md).
- The data objects: [Stops and locations](staypoints-and-locations.md) and [the trajectory hierarchy](trajectory-hierarchy.md).
- [Reference overview](../reference/index.md).
