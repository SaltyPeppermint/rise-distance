# 5. Drawing novel frontier terms

With `NovelTermCount` built ([Counting novel frontier terms](frontier_counting.md)),
we have four tables scoped to `(root, max_size)`:

- `novel[c][s]` — how many size-`s` terms in `curr` class `c` are absent from `prev`.
- `joint[(c, pc)][s]` — how many size-`s` terms in `curr` class `c` also live in `prev` class `pc`.
- `cover[c]` — the `prev` classes `pc` that have a nonempty `joint[(c, pc)]`.
- `matches[(c, idx)]` — every `NodeMatch { prev_class, prev_children }` witnessing that e-node `idx` in `c` exists in `prev`.

Now `FrontierContext` (driven via `GraphDrawer` / `CountTable` on
`NovelTermCount`) draws terms from `root` that are **guaranteed** to be:
1. **Novel** (`prev.lookup(t) == None`),
2. **Exact size `s`**,
3. **Distinct** (without replacement, zero rejection retries), and
4. **Terminating** even on cyclic e-graphs.

It achieves this by plugging a **two-state tree automaton** into the exact same
`draw_children`, `Weigher`, and `SampledTrie` machinery from
[Drawing terms from an e-graph](egraph_drawing.md).

> **Where the code lives:**
> - [`src/sampling/draw/frontier.rs`](../src/sampling/draw/frontier.rs) —
>   `FrontierPackage` (`Package<'a, L, N, NovelTermCount>`), `FrontierContext`,
>   `State`, `Branch`, `completes_some_match`
> - [`src/sampling/draw/mod.rs`](../src/sampling/draw/mod.rs) — shared
>   `Package`, `GraphDrawer`, `CountTable`, `Drawer`, `SamplePackage`, `draw_children`
> - [`src/sampling/weigher.rs`](../src/sampling/weigher.rs) — `Weigher`
> - [`src/sampling/draw/trie.rs`](../src/sampling/draw/trie.rs) — `SampledTrie`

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

## 2. Enumerating feasible branches

At `(c, s, state)`, `FrontierContext::branches` produces all feasible `Branch`
options — each carrying a `node_idx`, a `child_states` profile, the child
histograms, and the exact count `convolve_at(child_hists, s - 1) > 0`.

### Case A: `State::SharedWith(pc)` (`shared_branches`)

We must build a term that lands in `prev` class `pc`. The only valid way is to
pick an e-node `idx` in `c` and a `NodeMatch m` in `matches[(c, idx)]` with
`m.prev_class == pc`, and force every child `i` into
`State::SharedWith(m.prev_children[i])`:

```text
for each (idx, node) in curr[c].nodes:
    for each match m in matches[(c, idx)] where m.prev_class == pc:
        child_states = [SharedWith(pc_i) for pc_i in m.prev_children]
        child_hists  = [joint[(c_i, pc_i)] for each child]
        if convolve_at(child_hists, s - 1) > 0:
            emit Branch(idx, child_states, count, child_hists)
```

### Case B: `State::Novel` (`novel_branches`)

For each e-node `idx` in `c`, every child slot `i` can take any state in:

```text
slot_options[i] = [Novel] ++ [SharedWith(pc) for pc in cover[c_i]]
```

We iterate over the Cartesian product of `slot_options` (each tuple is an
**agreement profile**) and reject any profile that completes a recorded
`NodeMatch` of `(c, idx)`:

```text
for each (idx, node) in curr[c].nodes:
    for each profile in cartesian_product(slot_options):
        if completes_some_match(profile, matches[(c, idx)]):
            continue
        child_hists = [histogram(c_i, profile[i]) for each child]
        if convolve_at(child_hists, s - 1) > 0:
            emit Branch(idx, profile, count, child_hists)
```

where `completes_some_match(profile, matches)` is true iff some `m` in `matches`
has `profile == [SharedWith(pc) for pc in m.prev_children]`.

### Plugging into shared drawing

Once `branches` returns the feasible list, everything else is identical to
whole-graph drawing ([Drawing terms from an e-graph](egraph_drawing.md)):

1. `Weigher` picks a `Branch` (using `Count` or `Uniform` weights minus
   `cursor.used(...)`).
2. `cursor.step(branch_idx)` advances the `SampledTrie`.
3. `draw::draw_children` splits `s - 1` among the children and calls
   `construct(child_id, child_size, branch.child_states[i], child_rest, cursor)`.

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

1. **Match enumeration (`enumerate_matches`):**
   - Leaf `a` in `M` matches `A` → `cover[M]` gets `A`.
   - Leaf `b` in `M` matches `B` → `cover[M]` gets `B`.
   - Node `Add(M, M)` in `R` tries all pairs in `{A, B} × {A, B}`. Only `(A, B)`
     exists in `prev` (under `R_prev`), giving one match:
     `NodeMatch { prev_class: R_prev, prev_children: [A, B] }`.

2. **Counts (`whole`, `joint`, `novel`):**
   - `joint(M, A, 1) = 1` (`a`), `joint(M, B, 1) = 1` (`b`).
   - `whole(M, 1) = 2`, `non_novel(M, 1) = 1 + 1 = 2` → **`novel[M]` is empty**.
   - `joint(R, R_prev, 3) = joint(M, A, 1) * joint(M, B, 1) = 1` (`Add(a, b)`).
   - `whole(R, 3) = 2 * 2 = 4`, `non_novel(R, 3) = 1` → **`novel(R, 3) = 3`**.

3. **Drawing at `(R, s = 3, State::Novel)`:**
   Each child of `Add(M, M)` has options `[Novel, SharedWith(A), SharedWith(B)]`
   (9 profiles total):

   | Profile | Status | Count at budget 2 | Drawn term |
   | :--- | :--- | :---: | :--- |
   | `(SharedWith(A), SharedWith(B))` | Rejected (`completes_some_match`) | — | — |
   | Any of the 5 profiles containing `Novel` | Kept, but `novel[M]` is empty | 0 | — |
   | `(SharedWith(A), SharedWith(A))` | Feasible | 1 | `Add(a, a)` |
   | `(SharedWith(B), SharedWith(A))` | Feasible | 1 | `Add(b, a)` |
   | `(SharedWith(B), SharedWith(B))` | Feasible | 1 | `Add(b, b)` |

   Under `Policy::Count`, frontier drawing draws uniformly without replacement
   from `{Add(a, a), Add(b, a), Add(b, b)}` and can never produce `Add(a, b)`.
   *(Verified by `sampling::draw::frontier::tests::independent_frontier_draw_union_diagonal`.)*

---

## 4. Why it is exact (correctness sketch)

We prove two properties jointly by induction on size $s$:

- **(Shared)** If $\text{joint}(c, pc, s) > 0$, `construct(c, s, SharedWith(pc))`
  returns a size-$s$ term $t$ with $\text{prev.lookup}(t) = \text{Some}(pc)$.
- **(Novel)** If $\text{novel}(c, s) > 0$, `construct(c, s, Novel)` returns a
  size-$s$ term $t$ with $\text{prev.lookup}(t) = \text{None}$.

**Base case ($s = 1$, leaves):**
- **(Shared):** `shared_branches` picks a leaf $n$ with a match
  $m.\text{prev\_class} = pc$, meaning $\text{prev.lookup}(n) = \text{Some}(pc)$.
- **(Novel):** `novel_branches` picks a leaf $n$ whose empty profile `[]`
  completes no match, meaning $\text{prev.lookup}(n) = \text{None}$.

**Inductive step ($s > 1$):**
- **(Shared):** `shared_branches` picks $(n, m)$ with
  $m.\text{prev\_class} = pc$ and child sizes $s_i < s$ summing to $s - 1$.
  By IH (Shared), each child $t_i$ satisfies
  $\text{prev.lookup}(t_i) = \text{Some}(m.\text{prev\_children}[i])$, so
  $\text{prev.lookup}(n(t_1, \dots, t_k)) = \text{Some}(pc)$.
- **(Novel):** Suppose for contradiction that $t = n(t_1, \dots, t_k)$ had
  $\text{prev.lookup}(t) = \text{Some}(P)$. Then `prev` contains a node
  $n(q_1, \dots, q_k)$ in $P$ with $\text{prev.lookup}(t_i) = \text{Some}(q_i)$
  for every $i$.
  - No child slot could have been `Novel` (IH (Novel) would give
    $\text{prev.lookup}(t_i) = \text{None}$).
  - So every slot must be `SharedWith(pc_i)`, and IH (Shared) forces $pc_i = q_i$.
  - Because $t$ fits the root budgets, `enumerate_matches` is complete and
    recorded `{ prev_class: P, prev_children: [q_1, ..., q_k] }`.
  - Therefore `completes_some_match` would have rejected this profile —
    contradiction.

**No double-counting:** Because $\text{prev.lookup}(t_i)$ is unique for each
child $t_i$, every concrete term $n(t_1, \dots, t_k)$ fits **at most one**
`(idx, profile)` branch. Thus `novel_branches` partitions all novel terms of
$(c, s)$ with zero overlap, so
$\sum_{b} b.\text{count} = \text{novel}(c, s)$ and every term has a unique
pre-order path in `SampledTrie`.

---

## 5. Public API

```rust
// Grow budgets geometrically from `min(root)` until at least `min_extractable`
// novel terms are available, then prune tables to `max_size`.
let (max_size, package) = FrontierPackage::build(
    &result,
    search_step,
    min_extractable,
)?;

// Draw `count` distinct novel terms under `Policy::Count`, `Uniform`, or `Smallest`.
let terms = package.draw_samples(count, policy, seed)?;
```

### Possible future optimizations

Keeping the boundary between feasibility (`FrontierContext`) and selection
(`Weigher` / `SampledTrie`) intact makes two optimizations straightforward if
profiling ever calls for them:

1. **Lazy profile enumeration:** stream agreement profiles instead of
   materializing the full Cartesian product for high-arity operators.
2. **Branch / suffix caching:** cache feasible branches or suffix convolutions
   by `(c, s, state)` if large batches spend noticeable time recomputing them.
