# 2. Counting terms in an e-graph

Given a rebuilt e-graph and a canonical `root` e-class, we want to know:

> For each AST size `s`, how many distinct terms of exact size `s` can be
> extracted from `root`?

We need these counts for two reasons:
1. To find the **smallest** size limit `max_size` that yields at least
   `min_extractable` terms.
2. To guide exact top-down sampling without bias or rejection
   ([Drawing terms from an e-graph](egraph_drawing.md)).

Doing this naively hits two obstacles:
- **Cycles:** E-graphs frequently contain cycles like `X = {a, f(X)}`, which
  represent infinitely many terms.
- **Scale:** Most e-classes in a large e-graph either aren't reachable from
  `root` or can only ever contribute small subterms inside a size-bounded
  extraction.

This layer solves both with **size-layered DP** (`LayerTable`) and **root
budgets** (`RootBudgets`).

> **Where the code lives:**
> - [`src/sampling/count/budgets.rs`](../src/sampling/count/budgets.rs) —
>   `min_sizes`, `RootBudgets`, `ReachableSummary`, `SizeScan`, `search_min_size`
> - [`src/sampling/count/mod.rs`](../src/sampling/count/mod.rs) — generic
>   `LayerTable` DP kernel
> - [`src/sampling/count/whole.rs`](../src/sampling/count/whole.rs) —
>   `WholeScan` and `whole::count`
> - [`src/analysis/semilattice/ast_size.rs`](../src/analysis/semilattice/ast_size.rs) —
>   bottom-up `AstSize` analysis

---

## 1. Size-layered DP: why cycles are not a problem

Define `whole(c, s)` as the number of concrete terms of exact AST node count
`s` extractable from canonical e-class `c`.

An e-node $f(c_1, \dots, c_k)$ in class $c$ spends $1$ node on $f$ itself,
leaving $s - 1$ nodes to split among its $k$ children:

$$
\text{whole}(c, s) = \sum_{f(c_1, \dots, c_k) \in c} \; \sum_{s_1 + \dots + s_k = s - 1} \; \prod_{i=1}^{k} \text{whole}(c_i, s_i)
$$

Notice the key property: every child term has size $s_i \ge 1$, so **every
$s_i$ is strictly less than $s$**.

That means layer `s` only ever reads already-finished layers `1..s - 1`. Even
when e-classes form a cycle, the expanded `(e-class, size)` dependency graph is
**strictly acyclic**:

```text
E-graph cycle:  X = { a, f(X) }

Unfolded by size:
  (X, 1) ── a                 count = 1
  (X, 2) ── f((X, 1))         count = 1   [f(a)]
  (X, 3) ── f((X, 2))         count = 1   [f(f(a))]
  ...
```

No fixpoint iteration is needed — each `(c, s)` entry is computed once, in a
single sweep `s = 1, 2, 3, ...`.

---

## 2. The `LayerTable` kernel

`LayerTable<K, N>` is a generic size-layered counter parameterized by:
- **`K` (state key):** what is being counted (`Id` for whole-graph counting;
  `(Id, PrevId)` for joint novel-frontier counting in
  [Counting novel frontier terms](frontier_counting.md)).
- **`N` (node key):** identifies a single production so arity ≥ 3 nodes can
  cache suffix convolutions.

### How `node_count` evaluates one production

Given a production's children `[k_0, ..., k_{m-1}]` and child size budget
`total = s - 1`, `LayerTable::node_count` specializes by arity to avoid
unnecessary allocations:

| Arity | How it computes the count at $t = s - 1$ | Extra memory |
| :--- | :--- | :--- |
| **0 (leaf)** | $1$ if $t = 0$ ($s = 1$), else $0$ | None |
| **1 (unary)** | Direct lookup: $\text{hist}(k_0)[t]$ | None |
| **2 (binary)** | Pointwise convolution: $\sum_{a + b = t} \text{hist}(k_0)[a] \cdot \text{hist}(k_1)[b]$ | None |
| **$\ge 3$** | Incremental **suffix convolution cache** $S_i(t)$ | $m - 2$ sparse maps per active node |

For arity $m \ge 3$, $S_i(t)$ stores the number of ways children $i \dots m$
can sum to total size $t$ (for $i = 1, \dots, m - 2$). At each new layer $s$,
`node_count` extends each suffix table by just the single new total $t = s - 1$:

$$
S_i(t) = \sum_{\sigma \ge 1} \text{hist}(k_i)[\sigma] \cdot S_{i+1}(t - \sigma)
$$

Because $\sigma \ge 1$, $t - \sigma < t$ is already finalized. *(This requires
stepping $t$ in ascending order without gaps for each active node key.)*

When counting finishes, `LayerTable::into_data()` **drops the entire suffix
cache**. Top-down drawing recomputes suffix convolutions on demand only for the
arity ≥ 3 nodes it actually visits.

### Order-independent updates

Within layer `s`, `WholeScan::step` evaluates every active class against the
already-finalized `1..s - 1` data first, collects the new `(c, count)` pairs,
and only then inserts them into `data`. Separating evaluation from publication
keeps results completely independent of hash-map iteration order.

All counts use arbitrary-precision `BigUint` so they never overflow.

---

## 3. Root budgets: skipping irrelevant work

Counting every class in the e-graph up to `limit` wastes time and memory on
unreachable classes and oversized subterms. Instead, we scope all work to one
canonical `root` and size `limit` in two steps:

### Step 1: Minimum sizes (`min_sizes`)

`min_sizes(egraph)` runs one bottom-up `AstSize` pass to compute `min(c)`,
the smallest AST size extractable from each canonical class `c`.

Because `min_sizes` depends only on the e-graph (not on `limit`),
`search_min_size` computes it **once** and reuses it across every cap attempt
and final pruning.

### Step 2: Maximum useful sizes (`RootBudgets`)

`RootBudgets::new(egraph, root, limit, &mins)` computes `budget(c)`: the
**largest subterm size** class `c` can ever occupy inside *any* extraction from
`root` of size `<= limit`.

The intuition is simple: if parent class $p$ has budget $\text{budget}(p)$ and
an e-node $f(c_1, \dots, c_k)$ in $p$ is used, child $c_i$ gets whatever is
left after paying $1$ for $f$ and giving every sibling $c_j$ ($j \ne i$) its
*minimum* possible size:

$$
\begin{aligned}
\text{budget}(\text{root}) &= \text{limit} \\
\text{candidate\_budget}(c_i) &= \text{budget}(p) - 1 - \sum_{j \ne i} \min(c_j)
\end{aligned}
$$

A worklist relaxation propagates budgets downward from `root`, keeping the
**maximum** candidate budget any parent path can offer to each class.

#### Concrete example

Suppose `root` has `limit = 6` and contains `+(A, B)` where `min(A) = 1` and
`min(B) = 3`:

```text
          root (budget = 6)
             │
            +(A, B)         costs 1 node → 5 nodes left for A and B
           ╱     ╲
     A (min=1)   B (min=3)
```

- `A` can use at most `6 - 1 - 3 = 2` (when `B` takes its minimum size `3`).
- `B` can use at most `6 - 1 - 1 = 4` (when `A` takes its minimum size `1`).

Even though `root` has budget `6`, `A` never needs terms of size `3..=6` and
`B` never needs terms of size `5..=6`.

### Two automatic filters

From `RootBudgets`, two classes of work vanish automatically:

1. **Unreachable or over-budget classes** (those that never receive a budget
   $\ge \min(c)$) are omitted from `RootBudgets` entirely.
2. **Oversized e-nodes (`node_fits`)** inside a relevant class are skipped
   whenever their cheapest possible term exceeds the class budget:

   $$
   1 + \sum_{i=1}^{k} \min(c_i) > \text{budget}(c)
   $$

### Why capping is exact for `root`

In any extraction of size `<= limit` from `root`, every descendant e-class `c`
necessarily receives a subterm of size `<= budget(c)` (since every ancestor
paid `1` and every sibling paid at least its minimum). Therefore, dropping
entries above `budget(c)` removes **only** states that no size-`<= limit`
extraction from `root` can ever query.

> **Note:** Non-root classes are intentionally capped to what `root` can use.
> `WholePackage` and `FrontierPackage` are built for root-driven drawing, not
> as global all-class tables.

---

## 4. Finding the smallest usable size (`search_min_size`)

Usually we don't know the right `limit` in advance — we only know we want the
**smallest** root size `s` whose cumulative term count reaches
`min_extractable`.

If we guessed a huge `limit` upfront, `RootBudgets` would admit far too many
classes and we'd pay peak memory for that large cap even if the answer was
small.

Instead, both `whole::count` and `NovelTermCount::build` delegate to the shared
`budgets::search_min_size` driver, which grows `try_cap` **geometrically** from
`root_min = min(root)`:

1. **Inspect reachability once (`reachable_summary`):** a single iterative DFS
   from `root` computes:
   - `max_size: Option<usize>` — the exact maximum extractable AST size if the
     reachable subgraph is acyclic, or `None` if any cycle is reachable.
   - `classes` and `nodes` — reachable class/node counts (used by frontier
     counting's unchanged-subgraph shortcut).
2. **Grow caps geometrically (`doubling_caps`):** try
   `root_min`, `root_min + step`, `root_min + 2*step`, `root_min + 4*step`, ...,
   clamped to `summary.max_size` when acyclic.
3. **Scan layer by layer:** for each `try_cap`, compute `try_budgets` and step
   `s = 1..=try_cap` until cumulative `whole(root, s) >= min_extractable`.
4. **Prune in place:** as soon as size `s` crosses the threshold, drop
   `try_budgets`, tighten the already-computed histograms to
   `RootBudgets::new(egraph, root, s, &mins)`, drop the budget tables and
   `mins`, and assemble/return `(s, counts)` — no second DP pass is needed.

If an acyclic root runs out of sizes before reaching `min_extractable`,
`whole::count` returns `Err(found)` with the exact total number of extractable
terms.
