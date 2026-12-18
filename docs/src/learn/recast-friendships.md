# Social ties from co-presence (RECAST)

**Question.** Two people being at the same place at the same time may be a friendship or pure chance. How do I tell them apart in sparse mobility data such as phone or transit records?

This page explains the method (with one short code example) behind [`recast_from_staypoints`](../reference/measures/contact-network.md#fastmob.social.recast_from_staypoints) and the choices that change its result. To run contact networks end to end, open [Contact networks from stays](contact-networks.md). The walkthrough follows the author's blog post [How to find friendships in the city?](https://gustavohsantos.com/blog/how-to-find-friendships-in-the-city/), which applies it to the YJMOB100k data (100,000 people, 75 days, 500 m cells and 30-minute bins; Yabe et al. 2024, provided by Yahoo Japan Corporation).

## Concepts

| Term | Meaning |
| --- | --- |
| Encounter | Two people stay in the same place at the same time for at least `min_minutes_for_encounter`. |
| Persistence (regularity) | The share of days on which a pair meets. |
| Topological overlap | The share of neighbours two people have in common (Jaccard similarity of their contact sets). |
| Random replica | A synthetic network that keeps each person's number of contacts per day (in expectation) but draws the partners at random. It shows what chance alone produces. |
| `p_rnd` | The tail probability that sets the thresholds: with `p_rnd=1e-3`, only 1 in 1000 edges of the random network is above the cutoff. |

## From stays to encounters

<div class="figure">
<img src="../assets/blog/recast-stay_rule.webp" alt="Grid of 30-minute columns and location letters showing how isolated single-bin visits are treated as transitions, short gaps in the same place are filled, and a meeting needs both users present in the same bin.">
</div>
<p class="figure-caption">Turning sparse pings into stays and meetings. Figure from the blog post above, © Gustavo H. Santos.</p>

In the blog's example the 30-minute pings were prepared by hand as in the figure (single-bin visits treated as transitions, gaps of up to one hour in the same cell filled); this is data preparation, not a fastmob function. In general you start from staypoints (see [Stops and locations](staypoints-and-locations.md)). Each day is then a graph whose nodes are people and whose edges are pairs who met that day. The daily graphs are merged, counting how many days each edge appears.

## Separating friends from chance

The same two features are computed on the observed network and on random replicas. An edge is compared with the cutoffs taken from the replicas:

| Regularity above cutoff | Overlap above cutoff | Class |
| --- | --- | --- |
| yes | yes | **Friends** |
| yes | no | **Bridges**: meet often but share no circle, such as colleagues |
| no | yes | **Acquaintances**: meet rarely, but through common friends |
| no | no | **Random** encounters |

<div class="figure">
<img src="../assets/blog/recast-nulls.webp" alt="Distributions of regularity and topological overlap for observed contacts and for randomized contacts, with dashed cutoff lines.">
</div>
<p class="figure-caption">Observed against randomized contacts, with the cutoffs. Figure from the blog post above, © Gustavo H. Santos.</p>

## Run it

```python
from fastmob import Locations, Staypoints
from fastmob.social import recast_from_staypoints

result = recast_from_staypoints(
    Staypoints(stays),  # uid, location_id, started_at, finished_at
    Locations(cells, scope="global", scheme="external"),  # location_id, center_lat, center_lng
    min_minutes_for_encounter=30,
    p_rnd=1e-3,
    random_replicates=5,
    seed=42,
)
```

The call returns a `RecastResult` with one entry per contact: the two users (`source_users`, `target_users`), `edge_persistence`, `topological_overlap`, `classes` (codes of `RecastClass`), the two thresholds, and `mask(cls)` to select the contacts of one class. The blog's run on YJMOB100k (fastmob 0.3.4) found about 12.0 million contacts, 5.8 % of them friends. The paper reports a different contact count for its own pipeline settings, so treat these counts as illustrations, not benchmarks.

## Choices that change your results

| Choice | Effect |
| --- | --- |
| `p_rnd` | Smaller values need behaviour more distinct from chance, so fewer friends. |
| `min_minutes_for_encounter` | A longer minimum drops brief overlaps (default 5; the blog uses 30 for 30-minute bins). |
| `random_replicates`, `seed` | More replicas steady the cutoffs; fix the seed to reproduce a run. |
| Data sparsity | Sparse data favours regular ties such as housemates and colleagues; occasional friendships are missed. |

## How it stays fast

<div class="figure">
<img src="../assets/blog/recast-encounter-sweep.webp" alt="Stays in one cell sorted by start time, with a heap of active users: each new stay sets a cutoff and pairs with the users still active.">
</div>
<p class="figure-caption">Finding encounters in one cell with a sweep line and a min-heap. Figure from the blog post above, © Gustavo H. Santos.</p>

- Stays are bucketed by (day, location), sorted by start, and swept with a min-heap of active users, so only overlapping pairs are ever compared.
- Each person's neighbours are stored as Roaring bitmaps, which make the daily intersections and unions behind persistence cheap and small in memory; the topological overlap is then computed from a compact sorted-neighbour (CSR) layout.

<div class="figure">
<img src="../assets/blog/recast-roaring-persistence.webp" alt="A source row over three days: intersecting the daily bitmap with the set of already-seen neighbours adds a repeat; the union adds first-time neighbours.">
</div>
<p class="figure-caption">Counting repeats with bitmap intersections. Figure from the blog post above, © Gustavo H. Santos.</p>

## Assumptions to state in your methods

- Being in the same cell at the same time is treated as an encounter; the cell size is a spatial tolerance.
- Classes are statistical, not ground truth about friendship.
- Report the `p_rnd`, minimum duration, number of replicas and seed.

## Related API

RECAST is from Vaz de Melo et al. (2015). Related notebook: [Contact networks from stays](contact-networks.md). Related API: [contact network reference](../reference/measures/contact-network.md).
