# 4. Counting novel frontier terms

In guided equality saturation, we have two snapshots of an e-graph:
- **`prev`** — an earlier snapshot (the previous boundary), and
- **`curr`** — the current rebuilt e-graph after running more rewrites.

We want to sample **novel** terms from `root` in `curr`: terms extractable from
`curr` that **cannot be extracted from any e-class in `prev`** (not just
`prev`'s root, *any* class in `prev`). These are the terms that reflect
genuinely new equalities learned between `prev` and `curr`.

This document explains how `NovelTermCount::build` counts exact novel terms by
size and finds the smallest size with at least `min_extractable` novel terms.
[Drawing novel frontier terms](frontier_drawing.md) explains how those tables
are used to draw novel terms directly without rejection.

> **Prerequisite:** Read [Counting terms in an e-graph](egraph_counting.md)
> first — frontier counting reuses `LayerTable`, `node_count_with`,
> `IncrementalScan`, and `search_min_size`.
>
> **Where the code lives:**
> - [`src/sampling/count/novel.rs`](../src/sampling/count/novel.rs) —
>   `NovelTermCount`, `NovelScan`, `PrevNode`, `classify_reachable`, `GroupedPrevRaw`
> - [`src/previous.rs`](../src/previous.rs) — `PrevId`, `PrevSnapshot`,
>   `RollingSnapshots`, `Boundary`
> - [`src/sampling/draw/frontier.rs`](../src/sampling/draw/frontier.rs) —
>   `FrontierPackage::build`

---

## 1. The core insight: `prev`-class refinement

Why can't we just mark e-nodes added after `prev` as "new" and require at least
one new e-node?

Because **merging two old e-classes creates new terms out of old e-nodes**.
For example, if `prev` has `Add(a, b)` and `curr` unions `a` with `b`, then
`Add(a, a)`, `Add(b, a)`, and `Add(b, b)` are all brand-new terms even though
zero new e-nodes were created!

Instead, frontier counting relies on two fundamental properties of rebuilt
e-graphs:

1. **Uniqueness in `prev`:** Every concrete term $t$ belongs to at most one
   canonical `prev` e-class: $\text{prev.lookup}(t)$ returns $\text{Some}(pc)$
   for at most one $pc$, or $\text{None}$ if $t$ did not exist in `prev`.
2. **Class refinement:** Because classes are only unioned between `prev` and
   `curr`, every `prev` class $pc$ is contained in a **unique** `curr` class
   $c = \text{find}_{\text{curr}}(pc)$.

Therefore $\text{joint}(c, pc, s) = 0$ whenever $c \ne \text{find}_{\text{curr}}(pc)$,
so `joint` is keyed by `PrevId` alone, and the non-novel terms of $c$ partition
**cleanly with zero overlap**:

$$
\begin{aligned}
\text{whole}(c, s) &= \bigl|\{\, t \text{ of size } s \text{ extractable from } c \,\}\bigr| \\
\text{joint}(pc, s) &= \bigl|\{\, t \text{ of size } s \text{ extractable from } \text{find}_{\text{curr}}(pc) \mid \text{prev.lookup}(t) = \text{Some}(pc) \,\}\bigr| \\
\text{non\_novel}(c, s) &= \sum_{\text{find}_{\text{curr}}(pc) = c} \text{joint}(pc, s) \\
\text{novel}(c, s) &= \text{whole}(c, s) - \text{non\_novel}(c, s)
\end{aligned}
$$

---

## 2. How `prev` is represented (`PrevSnapshot`)

Keeping a full clone of `prev` in memory alongside `curr` and the DP tables
would double peak memory. Instead, during `eqsat::run` (when frontier sampling
is requested), a `Runner` hook maintains a two-slot rolling window
(`RollingSnapshots`) of the latest two distinct rebuilt boundaries, detected via
the exact invariant `effective_unions = egraph.nodes().len() - egraph.number_of_classes()`.

Each `PrevSnapshot` stores an exact-sized `Box<[Id]>` (`4 * raw_node_count`
bytes, zero `Vec` capacity slack) mapping each raw node ID `0..raw_node_count`
to its canonical owner `egraph.find(raw_id)` at that boundary. Because raw
nodes in `egg` are append-only, `curr.nodes()[..raw_node_count]` are **literally**
the raw nodes of `prev` — no global hashcons map is ever constructed.

---

## 3. Coinductive unchanged-class collapse (`classify_reachable`)

In a typical equality saturation step, much of the subgraph reachable from
`root` is completely unchanged between `prev` and `curr`. Before running any
DP, `classify_reachable` computes the coinductive **unchanged set** $U$ of
reachable canonical `curr` classes where every $c \in U$ satisfies:

1. **Single `prev` owner:** exactly one `prev` class $\phi(c)$ maps to $c$
   (not brand-new, and not merged with another `prev` class), detected by
   scanning raw nodes `0..prev_raw_count`.
2. **No new raw nodes:** no raw node at index $\ge \text{prev\_raw\_count}$
   maps to $c$. Using raw-node indices (rather than node-count cardinality)
   remains exact even under pruning analyses like `Math::ConstantFold`, where a
   class can gain a new `Constant` leaf while pruning a non-leaf node.
3. **Closed under children:** every child of every e-node in $c$ is also in $U$
   (computed by propagating `changed` upward along reverse edges).

By strong induction on term size $s$ (including on cyclic subgraphs), every
$c \in U$ satisfies:
- $\text{novel}(c, s) = 0$,
- $\text{cover}[c] = \{\phi(c)\}$, and
- $\text{joint}(\phi(c), s) = \text{whole}(c, s)$.

This yields three immediate savings:
- **Early exit:** if `root ∈ U`, `NovelTermCount::build` returns `Err(0)`
  immediately without running `AstSize` or allocating any DP tables (even on
  cyclic subgraphs).
- **Zero duplicate tables for $c \in U$:** unchanged classes compute and store
  only `whole[c]` — zero `joint` histograms, zero `joint` suffix caches, and
  zero `prev_nodes`. When a changed parent reads `joint(pc_i, s_i)` for a child
  $c_i \in U$, it reads `whole[c_i]` directly.
- **Zero `joint` work for brand-new classes:** classes with no `prev` owner
  have empty `cover[c]`, so their `novel[c]` is just `whole[c]`.

---

## 4. Lazy per-`pc` materialization and pruning-aware liveness

For changed, non-brand-new reachable classes, `GroupedPrevRaw` builds a compact
CSR index (`offsets` + `Vec<u32>`, ~4 bytes per relevant raw node) grouping
raw indices `0..prev_raw_count` by `curr.find(raw)`.

When a changed class $c$ first activates inside `search_min_size` (at
$s_c = \min(c)$), `NovelScan::materialize_prev_nodes` reads only $c$'s slice of
raw nodes and keeps those whose canonical `curr` image is **live** — i.e., still
present in the sorted `curr[c].nodes` (checked via `binary_search`, allocation-free
for leaves).

> **Why the liveness filter is required:** Under `Math::ConstantFold`,
> `Analysis::modify` prunes non-leaf e-nodes when a class folds to a constant.
> A `prev` e-node whose image was pruned from `curr[c].nodes` can no longer be
> extracted from `curr`; dropping it keeps `joint <= whole` exact and avoids
> `BigUint` subtraction underflow.

Each live `prev` e-node is stored per `PrevId` as:

```rust
struct PrevNode {
    node_idx: usize,                        // index of curr image in curr[c].nodes
    prev_children: SmallVec<[PrevId; 2]>,   // canonical prev child classes
}
```

Sorting and deduplicating each `pc`'s `Vec<PrevNode>` collapses congruent
`prev` raw nodes (including explanation-mode duplicates) and enables
$O(\log d)$ binary search during drawing.

---

## 5. Simultaneous incremental `whole` and `joint` stepping

`NovelScan` implements `IncrementalScan` and runs inside
`search::search_min_size` ([Counting terms in an e-graph](egraph_counting.md)):

```text
classify_reachable(curr, prev, root)         // compute U; if root ∈ U, return Err(0)
grouped_raw = GroupedPrevRaw::build(...)     // CSR over changed non-brand-new classes

for L in root_min..=upper:
    activate classes with L_0(c) <= L        // A* min-heap ordered by ctx(c) + min(c)
    for c in active_by_ctx (decreasing ctx): // s_c = L - ctx(c)
        whole_count = whole.step_class_count(c, s_c, &mins)
        if c ∈ U: continue
        if s_c == mins[c]: materialize_prev_nodes(c)
        step joint[pc][s_c] for each pc of c using node_count_with
            (reading whole[child_c] when child_c ∈ U, else joint[child_pc])
        if c == root:
            novel = whole_count - sum_pc joint[pc][L]
            term_count += novel
            if term_count >= min_extractable:
                drop A* heap, active buckets, mins, grouped_raw, suffix caches
                return Ok((L, NovelTermCount::assemble(...)))

return Err(term_count)
```

Because `search_min_size` stops at the exact winning size $s^*$ with zero cap
overshoot, no Phase 3 pruning pass is needed.

### Assembly (`NovelTermCount::assemble`)

`assemble` builds the drawer-facing tables in place:
- **`cover[c]`:** populated from keys of non-empty `joint` histograms (for
  changed classes) plus `phi(c)` for active unchanged classes.
- **`prev_nodes`:** retained only for `pc`s present in `joint`.
- **`unchanged_whole`:** moves `whole[c]` for active $c \in U$ out of `whole`
  with zero copy.
- **`data` (`novel`):** subtracts `joint[pc][s]` from `whole[c][s]` in place
  for changed classes and drops zero entries.

---

## 6. Termination bounds

- **Unchanged roots (`root ∈ U`):** exit immediately with `Err(0)` before any
  DP allocation, even on cyclic subgraphs.
- **Acyclic changed roots:** stop at `reachable_max_size` and return
  `Err(found)`.
- **Changed cyclic subgraphs with insufficient novel terms:** bounded
  externally by the driver's wall-clock timeout and cgroup RSS cap.
