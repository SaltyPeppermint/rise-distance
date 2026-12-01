# 1. Random term generation

Before any e-graph exists, we need random seed expressions of an **exact AST
size `n`** (total node count). `SizeUniformSampler` draws from a language
grammar so that **every valid term of size `n` has the exact same probability**,
even when the grammar includes binder operators like `Diff` or `Integral`.

> **Where the code lives:**
> - [`src/generator.rs`](../src/generator.rs) — `Grammar`, `Samplable`,
>   `SizeUniformSampler`
> - [`src/langs/math/generate.rs`](../src/langs/math/generate.rs) — Math grammar
>   (with binders `Diff` and `Integral`)
> - [`src/langs/prop/generate.rs`](../src/langs/prop/generate.rs) — Propositional
>   logic grammar (binder-free)
> - [`src/bin/start.rs`](../src/bin/start.rs) — Seed generation and eqsat
>   filtering

---

## The core idea: count first, then draw

Suppose you want to draw a random binary tree of exact size `5` uniformly.
You cannot just flip coins at each node — a split of `(1, 3)` might have far
more valid subtrees than `(2, 2)`.

Instead, the standard **Boltzmann / counting-method** approach splits the job
into two stages:

1. **Count bottom-up:** for every size `1..=target`, count exactly how many
   terms exist of each size, and how many ways `k` children can sum to a given
   size.
2. **Sample top-down:** at every decision (which operator shape? how to split
   the remaining size among children?), pick each option with probability
   proportional to the number of valid completions it leads to.

When every branch is weighted by its exact completion count, the weights
telescope along any root-to-leaf path and every term of size $n$ gets
probability $1 / \text{counts}[n]$.

---

## Why binders make this subtle

An ordinary `k`-ary operator takes `k` independent children of sizes summing to
`n - 1`. A **binder** `(op body var)` is different:

- It uses **2 nodes** for `op` and `var`, leaving `n - 2` nodes for `body`.
- It is **well-scoped** only when `var` actually occurs **free** in `body`.
- Binding `var` removes it from the term's free-variable set (so an outer
  binder cannot bind the same variable again unless another free occurrence
  remains — which it won't, since all occurrences are bound).

### The weighting pitfall

Imagine a tiny grammar with variables `x, y`, constant `c`, binary `+`, and
binder `bind`. Look at two bodies of size `3`:

- `(+ x c)` has **1** free variable (`{x}`) → **1** valid binder term:
  `(bind (+ x c) x)`.
- `(+ x y)` has **2** free variables (`{x, y}`) → **2** valid binder terms:
  `(bind (+ x y) x)` and `(bind (+ x y) y)`.

If you picked `body` uniformly and then picked one of its free variables,
`(bind (+ x c) x)` would be **twice as likely** as `(bind (+ x y) x)`.

To make every valid `(body, var)` pair equally likely, we must:
1. Sample `body` with probability **proportional to `|free(body)|`**, and
2. Pick `var` uniformly from `free(body)`.

---

## Stage 1: Bottom-up counting (`count_terms`)

Because an ordinary operator **unions** its children's free-variable sets (which
can overlap!), tracking only the *number* of free variables is not enough — two
children each with 1 free variable could union to `{x}` (size 1) or `{x, y}`
(size 2).

So `count_terms` tracks counts stratified by the **exact free-variable bitmask**
`S` (a subset of `grammar.vars`):

- **`by_fv[n][S]`** — number of size-`n` terms whose exact free-variable set is
  `S`.
- **`tuple_by_fv[k][m][S]`** — number of ordered `k`-tuples of terms whose
  sizes sum to `m` and whose free-variable sets union to `S`.

For each size $n = 1, \dots, \text{target}$, three updates run in order:

1. **Extend child tuples** for size $m = n - 1$:

   $$
   \begin{aligned}
   \text{tuple\_by\_fv}[0][0][\emptyset] &= 1 \\
   \text{tuple\_by\_fv}[k][m][S_L \cup S_R] &\mathrel{+}= \text{by\_fv}[j][S_L] \cdot \text{tuple\_by\_fv}[k - 1][m - j][S_R]
   \end{aligned}
   $$

2. **Ordinary arity-$k$ operators** (each contributes $|\text{ops}[k]|$ labels):

   $$
   \text{by\_fv}[n][S] \mathrel{+}= |\text{ops}[k]| \cdot \text{tuple\_by\_fv}[k][n - 1][S]
   $$

   *(At $n = 1$, each variable in `grammar.vars` is moved from mask $\emptyset$
   to its singleton mask $\{v\}$.)*

3. **Binder operators** (for $n \ge 3$, removing one free variable $v \in T$):

   $$
   \text{by\_fv}[n][T \setminus \{v\}] \mathrel{+}= |\text{binder}| \cdot \text{by\_fv}[n - 2][T]
   $$

After the DP finishes, `count_terms` collapses the bitmask dimension into the
three compact tables that top-down sampling actually reads:

| Table | Definition | Meaning |
| :--- | :--- | :--- |
| `counts[n]` | $\sum_S \text{by\_fv}[n][S]$ | Total valid terms of size $n$ |
| `fv_totals[n]` | $\sum_S \|S\| \cdot \text{by\_fv}[n][S]$ | Total valid `(body, var)` pairs with body size $n$ |
| `comps[k][m]` | $\sum_S \text{tuple\_by\_fv}[k][m][S]$ | Ordered $k$-tuples of terms with total size $m$ |

Counts are stored as `f64` because top-down sampling only needs relative
weights, not exact arbitrary-precision integers.

### Complexity and the binder-free fast path

With $V = |\text{vars}|$, target size $N$, and maximum arity $K$:
- **Memory:** $O(K N 2^V)$
- **Time:** $O(K N^2 4^V + |\text{binder}| \cdot N V 2^V)$

Because this is exponential in $V$, it is designed for small fixed variable
pools (like Math's `x` and `y`). Two important details:

- **Binder-free fast path:** If `grammar.binder` is empty, free variables never
  affect validity, so `count_terms` sets $V = 0$ (a single empty mask $2^0 = 1$)
  regardless of how many variable leaves the grammar has.
- **Grammar invariant:** When `grammar.binder` is non-empty, every variable in
  `grammar.vars` must appear **exactly once** in the leaf pool `ops[0]`.

---

## Stage 2: Top-down sampling (`gen_sized`)

To draw a term of exact size $n$:

1. **Pick a root shape** (`Arity(k)` or `Binder`), weighted by its exact count
   at size $n$:
   - `Arity(k)` has weight $|\text{ops}[k]| \cdot \text{comps}[k][n - 1]$
   - `Binder` has weight $|\text{binder}| \cdot \text{fv\_totals}[n - 2]$ (for $n \ge 3$)
2. **Pick an operator** uniformly from that shape's pool.
3. **Fill the children:**
   - **`Arity(k)`:** split $\text{left} = n - 1$ across $k$ children from left to
     right. With $r$ children still to size after the current one, pick size $j$
     with weight $\text{counts}[j] \cdot \text{comps}[r][\text{left} - j]$, then
     recurse. The last child takes whatever remains.
   - **`Binder`:** sample a `(body, var)` pair for body size $m = n - 2$ using
     rejection:
     1. Draw a candidate `body` uniformly at size $m$ via `gen_sized(rng, m)`.
     2. Accept with probability $|\text{free}(\text{body})| / |\text{vars}|$; otherwise retry.
     3. Pick `var` uniformly from $\text{free}(\text{body})$.

### Why binder rejection sampling is exact (and always terminates)

Multiply the three probabilities for any valid pair $(\text{body}, \text{var})$:

$$
\Pr(\text{propose body}) \cdot \Pr(\text{accept body}) \cdot \Pr(\text{pick var})
= \frac{1}{\text{counts}[m]} \cdot \frac{|\text{free}(\text{body})|}{|\text{vars}|} \cdot \frac{1}{|\text{free}(\text{body})|}
= \frac{1}{\text{counts}[m] \cdot |\text{vars}|}
$$

$|\text{free}(\text{body})|$ cancels completely! Every valid `(body, var)` pair
has the exact same probability, so conditioning on acceptance is **strictly
uniform**.

Each proposal succeeds with probability
$\text{fv\_totals}[m] / (|\text{vars}| \cdot \text{counts}[m])$. Because
`Shape::Binder` only gets positive weight at size $n$ when
$\text{fv\_totals}[n - 2] > 0$, the loop is never entered unless at least one
valid body exists.

---

## Downstream filtering in benchmark generation

`SizeUniformSampler` draws independently **with replacement** from the full
grammar. When building a benchmark corpus, two downstream stages filter the
stream:

- [`src/bin/start.rs`](../src/bin/start.rs) rejects seeds that saturate before
  hitting an eqsat resource limit (up to `--retry-limit` draws per term).
- [`scripts/generate_problems.py`](../scripts/generate_problems.py) deduplicates
  terms within each size bucket.

So the saved benchmark corpus is conditioned on non-saturation and uniqueness,
rather than being an unfiltered uniform sample of the grammar.
