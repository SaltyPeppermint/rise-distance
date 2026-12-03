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
> first — frontier counting reuses `LayerTable`, `RootBudgets`,
> `ReachableSummary`, and `search_min_size`.
>
> **Where the code lives:**
> - [`src/sampling/count/novel.rs`](../src/sampling/count/novel.rs) —
>   `NovelTermCount`, `NovelScan`, `NodeMatch`, `enumerate_matches`
> - [`src/previous.rs`](../src/previous.rs) — `PrevId`, `PrevSnapshot`,
>   `PrevIndex`, `PreviousLookup` (compact boundary snapshots to index `prev`)
> - [`src/sampling/draw/frontier.rs`](../src/sampling/draw/frontier.rs) —
>   `FrontierPackage::build`

---

## 1. The core insight: partition by `prev` e-class

Why can't we just mark e-nodes added after `prev` as "new" and require at least
one new e-node?

Because **merging two old e-classes creates new terms out of old e-nodes**.
For example, if `prev` has `Add(a, b)` and `curr` unions `a` with `b`, then
`Add(a, a)`, `Add(b, a)`, and `Add(b, b)` are all brand-new terms even though
zero new e-nodes were created!

Instead, frontier counting relies on one fundamental property of rebuilt
e-graphs:

> **In any rebuilt e-graph `prev`, every concrete term `t` belongs to at most
> one canonical e-class:** `prev.lookup(t)` returns `Some(pc)` for at most one
> `prev` class `pc`, or `None` if `t` does not exist in `prev`.

That means for any canonical class $c$ in `curr`, the non-novel terms of $c$
partition **cleanly with zero overlap** by which `prev` class $pc$ they land in:

$$
\begin{aligned}
\text{whole}(c, s) &= \bigl|\{\, t \text{ of size } s \text{ extractable from } c \,\}\bigr| \\
\text{joint}(c, pc, s) &= \bigl|\{\, t \text{ of size } s \text{ extractable from } c \mid \text{prev.lookup}(t) = \text{Some}(pc) \,\}\bigr| \\
\text{non\_novel}(c, s) &= \sum_{pc} \text{joint}(c, pc, s) \\
\text{novel}(c, s) &= \text{whole}(c, s) - \text{non\_novel}(c, s)
\end{aligned}
$$

Because two different `prev` classes can never contain the same concrete term,
summing $\text{joint}(c, pc, s)$ over $pc$ **never double-counts**.

---

## 2. How `prev` is represented (`PrevSnapshot` and `PrevIndex`)

Keeping a full clone of `prev` in memory alongside `curr` and the DP tables
would double peak memory. Instead, during `eqsat::run` (when frontier sampling
is requested), a `Runner` hook maintains a two-slot rolling window
(`RollingSnapshots`) of the latest two distinct rebuilt boundaries, detected via
the exact invariant `effective_unions = egraph.nodes().len() - egraph.number_of_classes()`.

Each `PrevSnapshot` stores an exact-sized `Box<[Id]>` (`4 * raw_node_count`
bytes, zero `Vec` capacity slack) mapping each raw node ID `0..raw_node_count`
to its canonical owner `egraph.find(raw_id)` at that boundary.

As soon as `runner.run` finishes, the unused rolling slot is dropped immediately.
When match enumeration needs to query `prev`, `result.prev_index()` translates
the first `raw_node_count` entries of `curr.nodes()` through `PrevSnapshot` to
build a compact hashcons map `PrevIndex` (`L -> PrevId`).

Crucially, `NovelTermCount::build` **drops `PrevIndex` immediately after match
enumeration finishes**, *before* `whole` and `joint` allocate their DP tables,
so `prev`'s index and the DP tables never overlap in peak memory.

---

## 3. End-to-end build loop (`NovelTermCount::build`)

Just like whole-graph counting, we don't know the winning size in advance, so
we grow `try_cap` geometrically from `min(root)`:

```text
mins     = min_sizes(curr)                   // computed once, reused throughout
root_min = mins[root]
summary  = reachable_summary(curr, root)     // exact acyclic max_size + reachable counts

for try_cap in doubling_caps(root_min, summary.max_size, initial_step):
    try_budgets = RootBudgets::new(curr, root, try_cap, &mins)

    // Phase 1: Match budgeted curr e-nodes against prev, then drop prev.
    prev = make_prev()
    (matches, all_unchanged) = enumerate_matches(curr, &prev, &try_budgets, summary)
    drop(prev)
    if all_unchanged:
        return Err(0)                        // entire reachable subgraph is identical to prev

    // Phase 2: Step whole and joint LayerTables together, size by size.
    term_count = 0
    for s in 1..=try_budgets.limit():
        whole_count    = whole.step(&try_budgets, s)
        root_non_novel = step_joint(&try_budgets, s)
        novel = whole(root, s) - root_non_novel
        term_count += novel

        if term_count >= min_extractable:
            // Phase 3: Prune in place to winning size `s` and assemble.
            drop(try_budgets)
            final_budgets = RootBudgets::new(curr, root, s, &mins)
            prune matches whose e-node no longer satisfies `final_budgets.node_fits`
            final_budgets.prune_histograms(&mut whole, |c| c)
            final_budgets.prune_histograms(&mut joint, |(c, _)| c)
            drop(final_budgets)
            drop(mins)
            return Ok((s, NovelTermCount::assemble(whole, joint, matches)))

return Err(last_term_count)
```

Let's walk through each of the three phases in detail.

---

## 4. Phase 1: Budget-aware match enumeration (`enumerate_matches`)

Before we can count `joint(c, pc, s)`, we need to know **which e-nodes in
`curr` correspond to e-nodes in `prev`**.

An e-node `f(c_1, ..., c_k)` in `curr` class `c` can produce a term in `prev`
class `pc` if and only if:
1. Each child `c_i` shares some term with a `prev` class `pc_i`, and
2. The translated node `f(pc_1, ..., pc_k)` exists in `prev` under class `pc`.

We record each such correspondence as a `NodeMatch`:

```rust
struct NodeMatch {
    prev_class: PrevId,                     // pc
    prev_children: SmallVec<[PrevId; 2]>,   // [pc_1, ..., pc_k]
}
```

### The bottom-up fixpoint

`enumerate_matches` maintains:
- **`cover[c]`**: set of `prev` classes known to share at least one term with
  `curr` class `c`.
- **`matches[(c, idx)]`**: list of `NodeMatch` witnesses for e-node `idx` in
  `curr` class `c`.

Only e-nodes that fit `try_budgets` (`node_fits`) are considered, while lookups
query the **complete** `prev` index (because a term is non-novel if it existed
in *any* `prev` class, not just `prev`'s root):

```text
repeat until no new matches are found:
    for each fitting e-node (c, idx, node):
        for each (pc_1, ..., pc_k) in cover[c_1] × ... × cover[c_k]:
            // Leaves (k = 0) have one empty tuple [].
            if prev.lookup(node with children [pc_1, ..., pc_k]) == Some(pc):
                record NodeMatch { prev_class: pc, prev_children: [pc_1, ..., pc_k] }
                insert pc into cover[c]
```

### Why this finds every non-novel term within `try_budgets`

Take any concrete term `t` of size `<= budget(c)` that is extractable from `c`
and also exists in `prev`:
- **Leaves (`size = 1`):** the empty Cartesian product `[]` queries the leaf
  directly in `prev` on pass 1 and inserts its `prev` class into `cover[c]`.
- **Internal nodes (`size > 1`):** every child subtree `t_i` is strictly
  smaller than `t` and fits `budget(c_i)` by root-budget propagation. By
  induction on term size, each child's `prev` class `pc_i` enters `cover[c_i]`,
  after which the Cartesian product visits `(pc_1, ..., pc_k)` and discovers
  the parent match.

Cycles in `curr` do not break this induction because any finite extracted term
strictly decreases in size from parent to child, and the fixpoint terminates
because the set of possible `(curr_node, prev_class, prev_children)` tuples is
finite.

### Early exit for unchanged subgraphs (`all_unchanged`)

If after the fixpoint:
- every reachable e-node matched (`matches.len() == summary.nodes`),
- every reachable class is covered (`cover.len() == summary.classes`), and
- every reachable class maps to **exactly one** `prev` class
  (`cover[c].len() == 1` for all `c`),

then the reachable subgraph of `curr` is 1-to-1 isomorphic to a subgraph of
`prev`. Zero novel terms can exist at *any* size — even if the subgraph is
cyclic — so `build` exits immediately with `Err(0)`.

---

## 5. Phase 2: Simultaneous `whole` and `joint` layer stepping

Once `matches` is built, we step two `LayerTable`s together for
`s = 1..=try_budgets.limit()`:

1. **`whole`** (key `Id`): counts all terms in `curr` at size $s$.
2. **`joint`** (key `(Id, PrevId)`): counts shared terms at size $s$ using the
   exact same `LayerTable` kernel over `matches`:

$$
\text{joint}(c, pc, s) =
\sum_{\substack{(n, m) \text{ in } c \\ m.\text{prev\_class} = pc}} \;
\sum_{s_1 + \dots + s_k = s - 1} \;
\prod_{i=1}^{k} \text{joint}\bigl(c_i,\, m.\text{prev\_children}[i],\, s_i\bigr)
$$

Each pair $(c, pc)$ inherits $\text{budget}(c)$ from its current class (since
every joint term of $(c, pc)$ is also a whole term of $c$). Just like `whole`,
every child size is strictly $< s$, so `step_joint` handles cyclic e-graphs in
a single pass per layer with **no fixpoint**.

At the end of layer $s$, `step_joint` returns
$\text{root\_non\_novel} = \sum_{pc} \text{joint}(\text{root}, pc, s)$,
and we immediately know the exact novel count at `root`:

$$
\text{novel}(\text{root}, s) = \text{whole}(\text{root}, s) - \sum_{pc} \text{joint}(\text{root}, pc, s)
$$

As soon as the cumulative novel count reaches `min_extractable`, we stop —
we never compute layers beyond the winning size `s`.

---

## 6. Phase 3: Final-size pruning and assembly

Because the winning size `s` can be smaller than `try_cap`, `matches`, `whole`,
and `joint` may contain classes, nodes, or histogram entries that are
unreachable at size `s`.

Before returning, `search_min_size` computes
`final_budgets = RootBudgets::new(curr, root, s, &mins)` and tightens everything
in place (no second DP pass):

1. `NovelScan::prune` drops any match whose class is outside `final_budgets` or
   whose e-node no longer satisfies `node_fits`.
2. `final_budgets.prune_histograms` drops out-of-budget classes and entries
   `> budget(c)` from both `whole` and `joint`.
3. `NovelTermCount::assemble` builds the final drawer-facing tables:
   - `cover[c]`: derived directly from the keys of nonempty `joint` histograms
     (so `cover[c]` only lists `prev` classes that actually have a shared term
     within `final_budgets`).
   - `novel[c]`: computed in place by subtracting `joint[(c, pc)][s]` from
     `whole[c][s]` and dropping zero entries.

---

## 7. Memory behavior and termination bounds

Understanding how `search_step` (`initial_step`) affects memory helps explain
why geometric cap doubling exists:

Raising `try_cap` increases memory in three places simultaneously:
1. More classes enter `RootBudgets`.
2. Every layer `s` stays active for more classes (`s <= budget(c)`), making
   histograms (and arity ≥ 3 suffix caches) denser at *every* layer.
3. `enumerate_matches` runs at `try_cap` before the scan knows the winning size.

Geometric doubling keeps `try_cap` within roughly `2x` of the needed headroom
above `min(root)` when novel terms exist at small sizes. When fewer than
`min_extractable` novel terms exist:
- **Acyclic subgraphs** stop at `summary.max_size` and return `Err(found)`.
- **Unchanged cyclic subgraphs** stop as soon as `try_budgets` covers every
  reachable e-node (`all_unchanged`) and return `Err(0)`.
- **Changed cyclic subgraphs with insufficient novel terms** are bounded
  externally by the driver's wall-clock timeout and cgroup RSS cap.
