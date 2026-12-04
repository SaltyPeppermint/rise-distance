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

This layer solves both with **size-layered DP** (`LayerTable`) and **incremental
stepping via shortest-path context costs** (`search_min_size`).

> **Where the code lives:**
> - [`src/sampling/count/search.rs`](../src/sampling/count/search.rs) —
>   `min_sizes`, `node_fits`, `IncrementalScan`, `search_min_size`
> - [`src/sampling/count/mod.rs`](../src/sampling/count/mod.rs) — generic
>   `LayerTable` DP kernel and `node_count_with`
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
  `PrevId` for joint novel-frontier counting in
  [Counting novel frontier terms](frontier_counting.md)).
- **`N` (node key):** identifies a single production so arity ≥ 3 nodes can
  cache suffix convolutions.

### How `node_count` / `node_count_with` evaluates one production

Given a production's children `[k_0, ..., k_{m-1}]` and child size budget
`total = s - 1`, `node_count_with` specializes by arity to avoid unnecessary
allocations:

| Arity | How it computes the count at $t = s - 1$ | Extra memory |
| :--- | :--- | :--- |
| **0 (leaf)** | $1$ if $t = 0$ ($s = 1$), else $0$ | None |
| **1 (unary)** | Direct lookup: $\text{hist}(k_0)[t]$ | None |
| **2 (binary)** | Pointwise convolution: $\sum_{a + b = t} \text{hist}(k_0)[a] \cdot \text{hist}(k_1)[b]$ | None |
| **$\ge 3$** | Incremental **suffix convolution cache** $S_i(t_i)$ | $m - 2$ sparse maps per active node |

For arity $m \ge 3$, $S_i$ stores the number of ways children $i \dots m - 1$
can sum to a target size (for $i = 1, \dots, m - 2$). Because prefix children
$0 \dots i - 1$ each require at least $\min(k_r)$ nodes, suffix table $S_i$ only
needs the tightened total:

$$
t_i(s) = (s - 1) - \sum_{r=0}^{i-1} \min(k_r)
$$

At each step after the node first fits ($1 + \sum_{r=0}^{m-1} \min(k_r) \le s$),
$t_i$ starts at $\sum_{r=i}^{m-1} \min(k_r)$ and increments by $+1$ per step:

$$
S_i(t_i) = \sum_{\sigma \ge \min(k_i)} \text{hist}(k_i)[\sigma] \cdot S_{i+1}(t_i - \sigma)
$$

This avoids storing oversized suffix entries above what the prefix can ever
query.

When counting finishes, `LayerTable::into_data()` **drops the entire suffix
cache**. Top-down drawing recomputes suffix convolutions on demand only for the
arity ≥ 3 nodes it actually visits.

All counts use arbitrary-precision `BigUint` so they never overflow.

---

## 3. Exact incremental stepping via context cost `ctx(c)`

Counting every class in the e-graph up to a guessed cap wastes time and memory
on unreachable classes, oversized subterms, and cap overshoot. Instead, we
scope all work to one canonical `root` and step the root limit
$L = \min(\text{root}), \min(\text{root}) + 1, \dots$ one by one:

### Step 1: Minimum sizes (`min_sizes`)

`min_sizes(egraph)` runs one bottom-up `AstSize` pass to compute $\min(c)$,
the smallest AST size extractable from each canonical class $c$.

### Step 2: Shortest-path context costs (`ctx(c)`)

If parent class $p$ uses an e-node $f(c_1, \dots, c_k)$, reaching child $c_i$
spends $1$ node on $f$ and at least $\min(c_j)$ on every sibling $c_j$
($j \ne i$). Every edge $p \to c_i$ therefore has a positive context cost:

$$
w(p \to c_i) = 1 + \sum_{j \ne i} \min(c_j) \ge 1
$$

Defining $\text{ctx}(c)$ as the shortest-path distance from `root` to $c$ under
weights $w$:
- Class $c$ can participate in a size-$L$ root extraction **iff** its
  activation threshold satisfies $L_0(c) = \text{ctx}(c) + \min(c) \le L$.
- Its exact budget at root limit $L$ is:

$$
\text{budget}_L(c) = L - \text{ctx}(c)
$$

Moreover, $\min(c)$ is a **consistent (monotone) A\* heuristic** for $w$,
because $\min(p) \le 1 + \sum_{j=1}^k \min(c_j) = w(p \to c_i) + \min(c_i)$ for
every edge. A min-heap ordered by $L_0(c) = \text{ctx}(c) + \min(c)$ therefore
pops classes in non-decreasing order of $L_0(c)$, and the first pop of any
class $c$ is guaranteed to have optimal $\text{ctx}(c)$.

#### Concrete example

Suppose `root` contains `+(A, B)` where `min(A) = 1` and `min(B) = 3`:

```text
          root (ctx = 0, min = 5, L_0 = 5)
             │
            +(A, B)         edge weights: w(root→A) = 4, w(root→B) = 2
           ╱     ╲
     A (min=1)   B (min=3)
     ctx = 4     ctx = 2
     L_0 = 5     L_0 = 5
```

At root limit $L = 6$:
- `A` computes only $s_A = 6 - 4 = 2$ (having computed $1$ at $L = 5$).
- `B` computes only $s_B = 6 - 2 = 4$ (having computed $3$ at $L = 5$).
- `root` computes $s_{\text{root}} = 6 - 0 = 6$.

Even though `root` reaches size `6`, `A` never computes sizes `3..=6` and `B`
never computes sizes `5..=6`.

---

## 4. Finding the smallest usable size (`search_min_size`)

Both `whole::count` and `NovelTermCount::build` delegate to
`search::search_min_size`:

1. **Compute acyclic bound (`reachable_max_size`):** a single iterative DFS
   from `root` computes the exact maximum extractable AST size if the reachable
   subgraph is acyclic, or `None` if any cycle is reachable.
2. **Step $L = \min(\text{root}), \min(\text{root}) + 1, \dots$ one by one:**
   - **Lazy activation:** pop from the A\* min-heap while $L_0(c) \le L$,
     relaxing outgoing edges and bucketing each activated class in
     `active_by_ctx[ctx(c)]`. Classes with $L_0(c) > s^*$ never allocate DP
     tables.
   - **Acyclic intra-step sweep:** iterate `active_by_ctx` in **decreasing
     order of $\text{ctx}(c)$** (equivalently, increasing $s_c = L - \text{ctx}(c)$).
     Every child query $(c_i, s_i)$ satisfies $s_i \le s_c - 1 < s_c$ and
     $s_i \le L - \text{ctx}(c_i)$, so $(c_i, s_i)$ was either computed at an
     earlier step $L' < L$ or earlier in the same step $L$ — strictly acyclic
     even on cyclic e-graphs, with no per-layer staging buffers.
   - **Oversized e-nodes (`node_fits`):** inside `step_class`, any e-node with
     $1 + \sum_i \min(c_i) > s_c$ is skipped.
3. **Zero cap overshoot and zero pruning:** as soon as cumulative counts at
   `root` (`ctx = 0`, processed last in step $L$) reach `min_extractable`,
   every active class has computed exactly sizes $\min(c) \dots L - \text{ctx}(c)$.
   `search_min_size` drops the A\* heap, buckets, and `min_sizes`, calls
   `scan.finish()`, and returns `(L, output)` directly.

> **Note:** Non-root classes are intentionally capped to what `root` can use
> at the winning size $L$. `WholePackage` and `FrontierPackage` are built for
> root-driven drawing, not as global all-class tables.

If an acyclic root reaches `max_size` before `min_extractable`,
`whole::count` returns `Err(found)` with the exact total number of extractable
terms.
