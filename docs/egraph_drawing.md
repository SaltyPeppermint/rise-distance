# 3. Drawing terms from an e-graph

Once we have the per-class size histograms from
[Counting terms in an e-graph](egraph_counting.md), we want to draw `count`
**distinct** terms of exact size from `root` — with **no duplicate retries** and
with a configurable sampling distribution (`Count`, `Uniform`, or `Smallest`).

A key architectural boundary makes this clean and reusable across both whole
and frontier sampling:

- **The drawer (`GraphDrawer` + `CountTable` impls in `whole` / `frontier`)**
  decides *which* choices are valid at each step (e-nodes, child-size splits,
  and—for frontier drawing—novelty states).
- **`Weigher`** decides *how to pick* among those already-valid choices.
- **`SampledTrie`** tracks previously drawn terms so no term is ever drawn
  twice, in **one pass per term with zero rejection retries**.

> **Where the code lives:**
> - [`src/sampling/draw/mod.rs`](../src/sampling/draw/mod.rs) — `Package`,
>   `GraphDrawer`, `CountTable`, `Drawer` trait, `SamplePackage` trait,
>   `draw_children`
> - [`src/sampling/draw/whole.rs`](../src/sampling/draw/whole.rs) —
>   `WholePackage` (`Package<'a, L, N, ClassHistograms>`) and `WholeContext`
> - [`src/sampling/weigher.rs`](../src/sampling/weigher.rs) — `Choice` and
>   `Weigher` (`Count` / `Uniform`)
> - [`src/sampling/draw/trie.rs`](../src/sampling/draw/trie.rs) — `SampledTrie`
>   and `DrawCursor`

---

## 1. Allocating draws across sizes

When `package.draw_samples(count, policy, seed)` is called:

- For **`Policy::Smallest`**, it ignores `count` and returns one deterministic
  term at the smallest available size (`Drawer::smallest`, using a fixed seed
  `[0, 0]`).
- For **`Policy::Count`** and **`Policy::Uniform`**, `greedy_distribute_alloc`
  walks `root_histogram()` in **ascending size order**, taking as many terms as
  available from each size bucket until `count` terms are allocated.

`Drawer::draw_batch` then checks up front that every requested `(size, req)`
bucket has at least `req` terms (returning `Err(DrawingError::InsufficientTerms)`
otherwise), draws each bucket without replacement, and sorts the drawn terms in
each bucket for deterministic output ordering.

---

## 2. Top-down recursive drawing

To draw one term of exact size `s` from canonical e-class `c` (`WholeContext::construct`):

1. **Enumerate feasible e-nodes:** for each e-node `n` in `c`, compute how many
   size-`s` terms it can produce by convolving its children's histograms at
   `child_budget = s - 1` (`convolve_at`). Drop any e-node with count `0`.
2. **Pick one e-node** using `Weigher`.
3. **Split `child_budget = s - 1` among the children (`draw_children`):**
   - For a **leaf** (arity 0): nothing to split.
   - For a **unary** node (arity 1): the single child gets `s - 1`.
   - For **arity `k >= 2`**: build right-to-left suffix convolutions
     `suffix[i]` = ways children `i..k` can sum to a given size (for binary
     nodes, `suffix[1]` is just the second child's histogram directly — no
     allocation needed).
   - Walk children $i = 0, \dots, k - 2$ from left to right. At child $i$, every
     size $s_i$ where both $\text{child\_hist}[i][s_i] > 0$ and
     $\text{suffix}[i + 1][\text{remaining} - s_i] > 0$ is a valid split with
     local weight
     $\text{child\_hist}[i][s_i] \cdot \text{suffix}[i + 1][\text{remaining} - s_i]$.
     `Weigher` picks $s_i$, we recurse to draw child $i$ at size $s_i$, and
     subtract $s_i$ from `remaining`.
   - The last child gets whatever `remaining` size is left.
4. **Append** the chosen node and its canonical parent e-class `Id` to the post-order `Guide<L>` (`RecExpr<L>` + parallel `origins: Vec<Id>`).

Because every recursive call strictly decreases `s`, drawing **always
terminates** even on cyclic e-graphs.

---

## 3. Selection policies (`Weigher`)

At every decision point (picking a branch or picking a child size), the drawer
hands `Weigher` a list of **already-valid** `Choice`s, each carrying its local
completion count.

| Policy | `Weigher` mode | Weight of each remaining choice | Resulting distribution |
| :--- | :--- | :--- | :--- |
| `Policy::Count` | `Weigher::Count` | Exact remaining unsampled completions | **Exact uniform** sampling without replacement over all remaining terms of that size |
| `Policy::Uniform` | `Weigher::Uniform` | Equal weight (`1`) for every non-exhausted choice | Uniform over local branching decisions (exhausted subtrees excluded) |
| `Policy::Smallest` | `Weigher::Uniform` | Single draw at minimum size with fixed seed `[0, 0]` | One deterministic smallest term |

Notice the difference between `Count` and `Uniform` on a skewed e-class: if
branch A leads to 100 terms and branch B leads to 1 term, `Count` picks A with
probability `100/101` (so every concrete term is equally likely), while
`Uniform` picks A or B `50/50` (giving rare structural shapes more exposure).
Neither policy can ever produce an invalid term or a duplicate.

---

## 4. Without-replacement sampling with zero retries (`SampledTrie`)

Why not just draw with replacement and discard duplicates? On skewed e-graphs
(especially under `Policy::Uniform`), a branch with 1 term might get picked 50%
of the time over and over, causing rejection sampling to stall or fail.

`SampledTrie` eliminates retries completely by exploiting one fact:

> **Every concrete term corresponds to a unique pre-order sequence of
> decisions** (branch index, child-0 size, child-0's decisions, child-1 size,
> child-1's decisions, ...).

So for each size bucket, we maintain a sparse **trie** of decision paths
already taken. Each trie node stores `drawn: u64` — how many previously drawn
root terms passed through that prefix.

### How `rest_total` computes exact remaining capacity

Suppose we are midway through drawing a root term, currently at some subtree
decision point. How many **total root terms** can be completed by taking a
given choice `choice` here?

It is the product of two numbers:
1. **`local_count`**: how many ways *this* subtree (and its remaining siblings)
   can be completed under `choice`.
2. **`rest_total`**: how many ways the *rest of the outer tree* (the
   not-yet-drawn right siblings of all our ancestors) can be completed once we
   return from this subtree.

$$
\begin{aligned}
\text{total capacity}(\text{choice}) &= \text{local\_count} \cdot \text{rest\_total} \\
\text{remaining capacity}(\text{choice}) &= \text{local\_count} \cdot \text{rest\_total} - \text{used}(\text{choice.key})
\end{aligned}
$$

Let's trace how `rest_total` updates as we recurse:
- At the **root**, there is no outer tree left to finish, so $\text{rest\_total} = 1$.
- When drawing **child $i$** of a multi-child node after picking its size $s_i$:
  the remaining right siblings $i+1 \dots k$ have
  $\text{rest\_count} = \text{suffix}[i+1][\text{remaining} - s_i]$ ways to be
  filled. So child $i$ receives:

  $$
  \text{child\_rest} = \text{rest\_count} \cdot \text{active\_rest}
  $$
- When drawing the **last child**, no right siblings remain, so it simply
  inherits `active_rest`.

#### Concrete example

Suppose `root = +(A, B)` at size `3`, where `A = {a1, a2}` (2 terms of size 1)
and `B = {b1, b2, b3}` (3 terms of size 1). There are `2 * 3 = 6` total root
terms.

1. **Draw 1** picks `a1` (left) and `b1` (right), recording path
   `[node=+, size_A=1, branch=a1, branch=b1]` in the trie (each edge gets
   `drawn = 1`).
2. **Draw 2** starts at `root`:
   - At `node=+`, `size_A=1`: we recurse into `A` with `child_rest = 3 * 1 = 3`
     (because `B` still has 3 ways to finish after `A`).
   - Inside `A`, choice `a1` has `local_count = 1`, so its total root capacity
     is `1 * 3 = 3`. The trie says `used(a1) = 1` (from `a1 + b1`).
     So `a1` has **`3 - 1 = 2`** remaining completions (`a1 + b2`, `a1 + b3`),
     while `a2` has **`1 * 3 - 0 = 3`** remaining completions!
   - Under `Weigher::Count`, `a1` gets weight `2` and `a2` gets weight `3` —
     the exact remaining unsampled counts (`2/5` vs `3/5`).
   - If Draw 2 picks `a1`, it then enters `B` along the existing trie node for
     `[+, 1, a1]`, where `used(b1) = 1` (capacity `1 - 1 = 0`, excluded!),
     `used(b2) = 0`, and `used(b3) = 0`. It picks uniformly between `b2` and
     `b3`.
   - If Draw 2 picks `a2` instead, `a2` is a brand-new trie edge!

### The off-trie fast path

As soon as `cursor` steps onto a **fresh** trie node (one with no recorded
children yet), no previous draw has ever taken this prefix. That means **every**
descendant choice has `used == 0`!

`cursor.active_rest(rest_total)` detects this (`!sampled.has_children(node)`)
and returns `None`. For the rest of that draw:
- `Weigher` skips `BigUint` capacity multiplications and trie lookups entirely,
- `cursor.step(key)` still records the new path in the trie so future draws
  avoid it.

In practice, once a draw diverges from earlier draws, it runs at full
unconstrained speed while still guaranteeing zero duplicates.
