# 5. Drawing novel frontier terms

With `NovelTermCount` built ([Counting novel frontier terms](frontier_counting.md)),
we have five tables scoped to `(root, max_size)`:

- `novel[c][s]` — how many size-`s` terms in changed `curr` class `c` are absent from `prev`.
- `joint[pc][s]` — how many size-`s` terms in changed `curr` class `find_curr(pc)` also live in `prev` class `pc`.
- `unchanged_whole[c][s]` — whole-graph counts for active unchanged classes `c ∈ U` (serving as `joint[phi(c)]`).
- `cover[c]` — the `prev` classes `pc` with nonempty shared counts in `c`.
- `prev_nodes[pc]` — live, deduplicated, sorted `PrevNode { node_idx, prev_children }` entries for each changed `pc` in `joint`.

Now `FrontierContext` (driven via `GraphDrawer` / `CountTable` on
`NovelTermCount`) draws terms from `root` that are **guaranteed** to be:
1. **Novel** (`prev.lookup(t) == None`),
2. **Exact size `s`**,
3. **Distinct** (without replacement, zero rejection retries), and
4. **Terminating** even on cyclic e-graphs.

It achieves this by plugging a **two-state tree automaton** into the exact same
`DrawSession::draw_node`, `Weigher::pick_streaming`, and path-compressed
`SampledTrie` machinery from
[Drawing terms from an e-graph](egraph_drawing.md).

> **Where the code lives:**
> - [`src/sampling/draw/frontier.rs`](../src/sampling/draw/frontier.rs) —
>   `FrontierPackage` (`Package<'a, L, N, NovelTermCount>`), `FrontierContext`,
>   `State`, `Branch`, `advance_odometer`
> - [`src/sampling/draw/mod.rs`](../src/sampling/draw/mod.rs) — shared
>   `Package`, `GraphDrawer`, `DrawSession` (with `draw_node`), `CountTable`,
>   `SamplePackage`
> - [`src/sampling/draw/weigher.rs`](../src/sampling/draw/weigher.rs) — `Weigher`
>   and `StreamVisitor`
> - [`src/sampling/draw/trie.rs`](../src/sampling/draw/trie.rs) — path-compressed
>   `SampledTrie` and `DrawCursor`

---

## 1. The core idea: a two-state tree automaton

When constructing a subtree top-down from `curr` class `c` at size `s`, we
always carry one of two **goals** (`State`):

```rust
enum State {
    Novel,              // subtree MUST NOT exist in any prev e-class
    SharedWith(PrevId), // subtree MUST land in this exact prev e-class
}
```

These two states map directly onto our precomputed histograms:

$$
\begin{aligned}
\text{histogram}(c, \text{Novel}) &= \text{novel}[c] \\
\text{histogram}(c, \text{SharedWith}(pc)) &= \text{joint}[(c, pc)]
\end{aligned}
$$

Notice there is **no "unconstrained / anything goes" state**. Every child is
assigned either `Novel` or one specific `SharedWith(pc)`. Because every
concrete term belongs to at most one `prev` class, these states partition all
terms of class `c` **disjointly**, which keeps counts exact and prevents
double-counting.

### Thinking of `Novel` as a proof obligation

We always start at the root with `(root, s, State::Novel)`.

Think of `State::Novel` as a **proof obligation**: *"guarantee that this
subtree cannot be reconstructed in `prev`."* At any e-node `f(c_1, ..., c_k)`,
there are two ways to fulfill that obligation:

1. **Discharge it right here:** assign every child a `SharedWith(pc_i)` such
   that `f(pc_1, ..., pc_k)` does **not** exist in `prev`. Even though every
   child exists in `prev`, their combination does not!
2. **Delegate it downward:** assign at least one child `State::Novel`. Because
   that child cannot be reconstructed in `prev`, no larger term containing it
   can exist in `prev` either.

#### Quick example

Suppose `prev` contains `F(A, B)` but *not* `F(B, B)`. At an e-node
`F(c_1, c_2)` under `State::Novel`:

| Child state profile | Allowed? | Why |
| :--- | :---: | :--- |
| `[SharedWith(A), SharedWith(B)]` | No | Reconstructs `F(A, B)` in `prev` |
| `[SharedWith(B), SharedWith(B)]` | Yes | **Discharges** obligation at `F` (`F(B, B)` is absent from `prev`) |
| `[Novel, SharedWith(B)]` | Yes | **Delegates** obligation to child 1 |
| `[Novel, Novel]` | Yes | **Delegates** obligation to both children |

---

## 2. Streaming feasible branches

At `(c, s, state)`, `FrontierContext::construct` streams feasible `Branch`
options directly into `session.pick_streaming` (`Weigher::pick_streaming` +
`StreamVisitor`) without allocating a `Vec<Branch>` or holding candidate lists
across recursion. Each yielded branch carries a `node_idx`, a `child_states`
profile, the child histograms, and the exact count
`convolve_at(child_hists, s - 1) > 0`.

### Case A: `State::SharedWith(pc)` (`visit_shared_branches` / `WholeContext` delegation)

- **Unchanged class (`c ∈ U`):** every e-node in `curr[c]` and every descendant
  is unchanged, so `FrontierContext::construct` delegates directly to
  `WholeContext` backed by `unchanged_whole`.
- **Changed class (`c ∉ U`):** we must build a term that lands in `prev` class
  `pc`. `visit_shared_branches` iterates `prev_nodes[pc]` directly and forces
  every child `i` into `State::SharedWith(pn.prev_children[i])`:

```text
for each pn in prev_nodes[pc]:
    child_hists = [joint_histogram(c_i, pc_i) for each child]
    if convolve_at(child_hists, s - 1) > 0:
        if visitor.visit(branch_idx, count, Branch(pn.node_idx, child_states, child_hists)):
            return
```

### Case B: `State::Novel` (`visit_novel_branches`)

For each e-node `idx` in `c`, we first pre-resolve existing histograms per child
slot (pruning any state with an empty histogram and skipping the entire e-node
if any slot is empty):

```text
slot_options[i] = [(Novel, novel[c_i])] ++ [(SharedWith(pc), joint[c_i, pc]) for pc in cover[c_i]]
```

We then walk combinations in lexicographic order using a zero-allocation
in-place odometer (`advance_odometer`), rejecting any all-`SharedWith` profile
that matches a live `PrevNode` in any `pc ∈ cover[c]` (checked via binary search
in `prev_nodes[pc]`):

```text
for each (idx, node) in curr[c].nodes:
    pre-resolve non-empty slot_options[0..arity] (or skip node)
    for each (child_states, child_hists) via advance_odometer(slot_options):
        if completes_prev_node(c, idx, child_states):
            continue
        if convolve_at(child_hists, s - 1) > 0:
            if visitor.visit(branch_idx, count, Branch(idx, child_states, child_hists)):
                return
```

### Plugging into shared drawing

`session.pick_streaming` returns the single winning `(branch_idx, branch)`, and
everything else is identical to whole-graph drawing
([Drawing terms from an e-graph](egraph_drawing.md)):

1. `session.pick_streaming` selects one `Branch` in two $O(1)$-memory passes
   (preserving exact `Count` and `Uniform` distributions and RNG draws).
2. `session.step(branch_idx)` advances the path-compressed `SampledTrie`.
3. `session.draw_node` splits `s - 1` among the children and calls
   `construct(child_id, child_size, branch.child_states[i], child_rest, session)`.

`Weigher` and `SampledTrie` never need to know anything about novelty — they
only ever see valid frontier branches and valid size splits.

---

## 3. Worked example: `Add(a, b)` after `union(a, b)`

Suppose `prev` contains `a`, `b`, and `Add(a, b)`, and `curr` merges `a` and `b`:

```text
prev:  A = { a },   B = { b },   R_prev = { Add(A, B) }
curr:  M = { a, b },             R      = { Add(M, M) }
```

Let's trace both counting and drawing at `root = R`, `s = 3`:

1. **Live `prev` e-nodes (`prev_nodes`):**
   - `M` is merged from `A` and `B`, with `prev_nodes[A] = [a]` and `prev_nodes[B] = [b]`.
   - `R` has `prev_nodes[R_prev] = [(idx_Add, [A, B])]`.

2. **Counts (`whole`, `joint`, `novel`):**
   - `joint(A, 1) = 1` (`a`), `joint(B, 1) = 1` (`b`).
   - `whole(M, 1) = 2`, `non_novel(M, 1) = 1 + 1 = 2` → **`novel[M]` is empty**.
   - `joint(R_prev, 3) = joint(A, 1) * joint(B, 1) = 1` (`Add(a, b)`).
   - `whole(R, 3) = 2 * 2 = 4`, `non_novel(R, 3) = 1` → **`novel(R, 3) = 3`**.

3. **Drawing at `(R, s = 3, State::Novel)`:**
   Each child of `Add(M, M)` has options `[Novel, SharedWith(A), SharedWith(B)]`
   (9 profiles total):

   | Profile | Status | Count at budget 2 | Drawn term |
   | :--- | :--- | :---: | :--- |
   | `(SharedWith(A), SharedWith(B))` | Rejected (`completes_prev_node`) | — | — |
   | Any of the 5 profiles containing `Novel` | Kept, but `novel[M]` is empty | 0 | — |
   | `(SharedWith(A), SharedWith(A))` | Feasible | 1 | `Add(a, a)` |
   | `(SharedWith(B), SharedWith(A))` | Feasible | 1 | `Add(b, a)` |
   | `(SharedWith(B), SharedWith(B))` | Feasible | 1 | `Add(b, b)` |

   Under `Policy::Count`, frontier drawing draws uniformly without replacement
   from `{Add(a, a), Add(b, a), Add(b, b)}` and can never produce `Add(a, b)`.
   *(Verified by `sampling::draw::frontier::tests::frontier_exhaustive_draw_both_policies_and_stable_order`.)*

---

## 4. Why it is exact (correctness sketch)

We prove two properties jointly by induction on size $s$:

- **(Shared)** If $\text{joint}(c, pc, s) > 0$, `construct(c, s, SharedWith(pc))`
  returns a size-$s$ term $t$ with $\text{prev.lookup}(t) = \text{Some}(pc)$.
- **(Novel)** If $\text{novel}(c, s) > 0$, `construct(c, s, Novel)` returns a
  size-$s$ term $t$ with $\text{prev.lookup}(t) = \text{None}$.

**Base case ($s = 1$, leaves):**
- **(Shared):** `visit_shared_branches` picks a live `PrevNode` `pn` in
  `prev_nodes[pc]`, meaning $\text{prev.lookup}(n) = \text{Some}(pc)$.
- **(Novel):** `visit_novel_branches` picks a leaf $n$ whose empty profile `[]`
  completes no `PrevNode`, meaning $\text{prev.lookup}(n) = \text{None}$.

**Inductive step ($s > 1$):**
- **(Shared):** `visit_shared_branches` picks a live `PrevNode` `pn` in
  `prev_nodes[pc]` and child sizes $s_i < s$ summing to $s - 1$.
  By IH (Shared), each child $t_i$ satisfies
  $\text{prev.lookup}(t_i) = \text{Some}(\text{pn.prev\_children}[i])$, so
  $\text{prev.lookup}(n(t_1, \dots, t_k)) = \text{Some}(pc)$.
- **(Novel):** Suppose for contradiction that $t = n(t_1, \dots, t_k)$ had
  $\text{prev.lookup}(t) = \text{Some}(P)$. Then `prev` contains a node
  $n(q_1, \dots, q_k)$ in $P$ with $\text{prev.lookup}(t_i) = \text{Some}(q_i)$
  for every $i$.
  - No child slot could have been `Novel` (IH (Novel) would give
    $\text{prev.lookup}(t_i) = \text{None}$).
  - So every slot must be `SharedWith(pc_i)`, and IH (Shared) forces $pc_i = q_i$.
  - Because $t$ is extractable in `curr` within $s^*$, the live `prev` e-node
    `(idx, [q_1, ..., q_k])` was materialized in `prev_nodes[P]` and $P \in \text{cover}[c]$.
  - Therefore `completes_prev_node` would have rejected this profile —
    contradiction.

**No double-counting:** Because $\text{prev.lookup}(t_i)$ is unique for each
child $t_i$, every concrete term $n(t_1, \dots, t_k)$ fits **at most one**
`(idx, profile)` branch. Thus `visit_novel_branches` partitions all novel terms
of $(c, s)$ with zero overlap, so
$\sum_{b} b.\text{count} = \text{novel}(c, s)$ and every term has a unique
pre-order path in `SampledTrie`.

---

## 5. Public API

```rust
// Step incrementally from `min(root)` via `ctx(c)` until at least
// `min_extractable` novel terms are available.
let (max_size, package) = FrontierPackage::build(&result, min_extractable)?;

// Draw `count` distinct novel terms under `Policy::Count`, `Uniform`, or `Smallest`.
let terms = package.draw_samples(count, policy, seed)?;
```

### Possible future optimizations

Keeping the boundary between feasibility (`FrontierContext`) and selection
(`Weigher` / `SampledTrie`) intact makes further optimizations straightforward
if profiling ever calls for them:

1. **Factored `novel_branches` (leftmost-`Novel` decomposition):** if large
   `|cover|` values ever make odometer *CPU time* (rather than memory, which
   streaming already keeps $O(1)$) a bottleneck, see
   [`FRONTIER_OPTIMIZATIONS.md`](../FRONTIER_OPTIMIZATIONS.md).
2. **Branch / suffix caching:** cache feasible branches or suffix convolutions
   by `(c, s, state)` if large batches spend noticeable time recomputing them.
