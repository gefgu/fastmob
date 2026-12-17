# How Fastkit-Mobility is fast

**Question.** Why can the same measure take seconds in one library and milliseconds in another, and what does that mean for how I write my code?

Most mobility libraries keep one Python object per person or per trajectory and loop over them in pandas `groupby`/`apply` calls, computing one distance at a time in Python. The time goes to creating, sorting and copying objects, not to the arithmetic. Fastkit-Mobility keeps the data in flat columns and computes in a parallel Rust core instead. This page explains the path a call takes. The numbers are on the [benchmarks page](benchmarks.md); here you get the reasons.

## The path of one call

<div class="figure">
<img src="../assets/paper/fig-call-path.svg" alt="Six steps: a dataframe in any supported library, validation of the columns, factorization of user ids into integers, a user index of row ranges, a parallel Rust kernel, and the result returned in the caller's dataframe type.">
</div>
<p class="figure-caption">Almost every public function follows the same six steps. Figure from the Fastkit-Mobility paper.</p>

1. **Validation.** Narwhals reads your pandas, Polars or PyArrow dataframe through one code path. Columns are found by name or guessed (`uid`, `datetime`, `lat`, `lng`), and their types are checked once.
2. **Factorization.** String or arbitrary user ids become dense integers, so the core never compares strings.
3. **User index.** If the table is already grouped by user and sorted by time, each user is just a range of rows. Otherwise the table is regrouped and sorted once. Either way the core sees a list of `start:end` ranges.
4. **Rust kernel.** The kernel runs over the ranges in parallel across users. Distance kernels use SIMD haversine where the build enables it. There is no per-point Python.
5. **Arrow crossing.** Numeric columns are normalized to Arrow and handed to the core as buffers; columns that are already Arrow are not copied.
6. **Return.** The result comes back in the type you passed in: pandas in, pandas out; Polars in, Polars out.

## Two ways a table can arrive

| Case | What happens | What you can do |
| --- | --- | --- |
| **Presorted** | Rows are already grouped by user and sorted by time. Ranges are read straight from the table. | Sort once when you load the data, then call as many measures as you like. |
| **Indexed** | Rows are in any order. The library builds the ranges (a sort) before computing. | Nothing; it works, with a one-off cost per call. |

If you call many functions on the same data, sorting once yourself and keeping the table sorted gives the presorted speed for all of them.

## How the ranges are collected and used

<div class="figure">
<img src="../assets/diagrams/indexed_ranges_workflow.svg" alt="Workflow that collects the row range of each user and passes the ranges to the compute kernel.">
</div>

<div class="figure">
<img src="../assets/diagrams/individual_workflow_optimization.svg" alt="Workflow of an individual measure: ranges per user, parallel kernel, one result row per user.">
</div>

## Why a pandas loop is slower: a worked comparison

The segmentation walkthrough below comes from two posts on the author's blog, which dig into the code of other libraries line by line: [Why is Fastkit-Mobility so much faster than movingpandas?](https://gustavohsantos.com/blog/why-fastkit-mobility-is-so-much-faster-than-movingpandas/) and [Why fastkit-mobility is so much faster than scikit-mobility?](https://gustavohsantos.com/blog/why-fastkit-mobility-is-so-much-faster/).

For a segmentation such as the angle change, the other library builds a trajectory object for each user, splits each one in Python, and copies the pieces into new objects. When the author timed it, most of the run was spent on that bookkeeping and very little on the angle arithmetic.

<div class="figure">
<img src="../assets/blog/mpd-movingpandas_breakdown.webp" alt="Stacked bar showing where a movingpandas segmentation spends its time: creating and copying trajectory objects dominates the actual splitting.">
</div>
<p class="figure-caption">Where the time goes in a Python-object segmentation. Figure from the blog post above, © Gustavo H. Santos.</p>

<div class="figure">
<img src="../assets/blog/mpd-data_layout.webp" alt="Diagram contrasting one Python object per trajectory with flat column arrays plus per-user row ranges.">
</div>
<p class="figure-caption">One object per trajectory against flat arrays with row ranges. Figure from the blog post above, © Gustavo H. Santos.</p>

The same call in Fastkit-Mobility is one function over the whole table:

```python
from fastmob.preprocessing import segment

segmented = segment(day, method="angle_change", min_angle=45)  # adds a segment_id column
```

The segment boundaries follow the same rule as movingpandas' angle-change splitter. One deliberate difference: `segment` never drops rows, where movingpandas drops short pieces; see [Cleaning and segmentation](../learn/clean-and-segment.md).

## What this means for your code

- Keep the data as a dataframe and call the function once for all users; do not loop over users yourself.
- Sort by user and time once, after loading.
- Reuse the result of expensive steps (staypoints, road graphs) instead of recomputing them per function.
- Speed-ups depend on the data, the machine and whether the input is sorted; see [how the comparisons are made](benchmarks.md#setup).

See also: [Architecture and design limits](../learn/architecture.md).
