#import "../theme.typ": *

= Whole-Graph Size-Layered DP

== Motivation: Exact-Size Sampling

*Goal:* Sample exact-size ASTs from a rebuilt e-graph at `root` without rejection sampling or size bias.

#v(6pt)
#grid(
  columns: (1fr, 1fr),
  column-gutter: 16pt,
  callout(title: "1. Whole-Graph Counting", color: accent, bg: accent-light)[
    $"whole"(c, s)$ = distinct size-$s$ terms in class $c$.
  ],
  callout(title: "2. Novel Frontier Counting", color: teal, bg: teal-light)[
    $"novel"(c, s)$ = size-$s$ terms in $c$ absent from *all* `prev` classes.
  ],
)

#pause
#v(8pt)
*Obstacles:*
- *Cycles:* `X = {a, f(X)}` $arrow$ infinitely many terms.
- *Scale:* unreachable classes & oversized subterms.

// #v(4pt)
// *Roadmap:* Baseline DP & frontier model $arrow$ *3 counting optimizations* $arrow$ *exact drawing & 2 drawing optimizations*.

---

== Size-Layered DP: Unfolding Cycles into a DAG

Each e-node $f(c_1, dots, c_k) in c$ costs *1*, leaving *$s - 1$* for its children:

$
  "whole"(c, s) = sum_(f(c_1, dots, c_k) in c) thick sum_(s_1 + dots + s_k = s - 1) thick product_(i=1)^k "whole"(c_i, s_i)
$

#v(4pt)
#grid(
  columns: (1.05fr, 0.95fr),
  column-gutter: 16pt,
  align: (left + horizon, center + horizon),
  [
    *No fixpoint needed:*
    - Every child has $s_i >= 1$ $arrow$ *$s_i <= s - 1 < s$*.
    - States `(class, size)` form a *strict DAG*.
    - Single sweep $s = 1, 2, 3, dots$ (each entry once).
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      Classes at layer $s$ can be evaluated in any order#footnote[Counts use arbitrary-precision integers because the number of size-$s$ terms grows rapidly with $s$.].
    ]
  ],
  [
    #pause
    #diagram(
      spacing: (14mm, 8mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0, 0),
        [*Cyclic* \ `X = {a, f(X)}`],
        fill: rose-light,
        stroke: 1pt + rose,
        corner-radius: 5pt,
        inset: 6pt,
        name: <cyc>,
      ),
      edge(<cyc>, "->", loop: 0deg, label: [`f`]),

      node(
        (0, 1.3),
        [`(X, 1)` \ `a` (1)],
        fill: accent-light,
        stroke: 1pt + accent,
        corner-radius: 5pt,
        inset: 5pt,
        name: <s1>,
      ),
      node(
        (1, 1.3),
        [`(X, 2)` \ `f(a)` (1)],
        fill: accent-light,
        stroke: 1pt + accent,
        corner-radius: 5pt,
        inset: 5pt,
        name: <s2>,
      ),
      node(
        (2, 1.3),
        [`(X, 3)` \ `f(f(a))` (1)],
        fill: accent-light,
        stroke: 1pt + accent,
        corner-radius: 5pt,
        inset: 5pt,
        name: <s3>,
      ),
      edge(<s1>, <s2>, "->", label: [`f`]),
      edge(<s2>, <s3>, "->", label: [`f`]),
    )
    #v(2pt)
    #text(size: 12pt, fill: muted)[Unfolding `(X, s)` breaks every cycle.]
  ],
)

---

== Size-Layered DP Transition (Convolution)

*Shared DP table:*
- Sparse histograms $"hist"(x)[s]$.
- Reused for `whole` & `joint`.

#v(6pt)
*Node count* at child budget $t = s - 1$:
$
  "count"(x_1, dots, x_k; t) = ("hist"(x_1) * dots * "hist"(x_k))[t]
$
where $*$ is *discrete histogram convolution*:
$
  (A * B)[t] = sum_(a + b = t) A[a] dot B[b]
$
- Leaf ($k = 0$): $1$ iff $t = 0$.

#grid(
  columns: (1.05fr, 0.95fr),
  column-gutter: 16pt,
  align: (left + top, left + top),
  // [
  //   *Shared DP table:*
  //   - Sparse histograms $"hist"(k)[s]$.
  //   - Reused for `whole` & `joint`.

  //   #v(6pt)
  //   *Node count* at child budget $t = s - 1$:
  //   $
  //     "count"(k_0, dots, k_(m-1); t) = ("hist"(k_0) * dots * "hist"(k_(m-1)))[t]
  //   $
  //   where $*$ is *discrete histogram convolution*:
  //   $
  //     (A * B)[t] = sum_(a + b = t) A[a] dot B[b]
  //   $
  //   - Leaf ($m = 0$): $1$ iff $t = 0$.
  // ],
  // [
  //   #pause
  //   *Right-to-left suffix convolution*#footnote[Arity-$>= 3$ nodes cache sparse suffix maps $S_1 dots S_(m-2)$ and drop them after counting.]:
  //   $
  //     S_(m-1) & = "hist"(k_(m-1)) \
  //         S_i & = "hist"(k_i) * S_(i+1) \
  //     "count" & = S_0 (t)
  //   $
  // #v(4pt)
  // #align(center)[
  //   #diagram(
  //     spacing: (11mm, 11mm),
  //     node-stroke: 1pt + navy,
  //     edge-stroke: 1pt + slate,
  //     node(
  //       (0, 0),
  //       [$S_(m-1)$],
  //       fill: bg-code,
  //       stroke: 0.9pt + slate,
  //       corner-radius: 4pt,
  //       inset: 6pt,
  //       name: <sm>,
  //     ),
  //     node((1, 0), [$dots$], stroke: none, inset: 3pt, name: <dots>),
  //     node(
  //       (2, 0),
  //       [$S_1$],
  //       fill: accent-light,
  //       stroke: 1pt + accent,
  //       corner-radius: 4pt,
  //       inset: 5pt,
  //       name: <s1>,
  //     ),
  //     node(
  //       (3, 0),
  //       [*$S_0$*],
  //       fill: teal-light,
  //       stroke: 1.1pt + teal,
  //       corner-radius: 4pt,
  //       inset: 5pt,
  //       name: <s0>,
  //     ),
  //     node(
  //       (2, 1),
  //       [$k_1$],
  //       fill: bg-code,
  //       stroke: 0.8pt + slate,
  //       corner-radius: 4pt,
  //       inset: 4pt,
  //       name: <k1>,
  //     ),
  //     node(
  //       (3, 1),
  //       [$k_0$],
  //       fill: bg-code,
  //       stroke: 0.8pt + slate,
  //       corner-radius: 4pt,
  //       inset: 4pt,
  //       name: <k0>,
  //     ),
  //     edge(<sm>, <dots>, "->"),
  //     edge(<dots>, <s1>, "->"),
  //     edge(<s1>, <s0>, "->", label: [$*$]),
  //     edge(<k1>, <s1>, "->", label: [$*$], label-side: right),
  //     edge(<k0>, <s0>, "->", label: [$*$], label-side: right),
  //   )
  // ]
  // ],
)

---

== Baseline Scoping: Min Sizes & Top-Down Budgets

#grid(
  columns: (1.08fr, 0.92fr),
  column-gutter: 16pt,
  align: (left + horizon, center + horizon),
  [
    *1. Minimum AST sizes:*
    - Bottom-up fixpoint $arrow$ $"min"(c)$ = smallest AST size in $c$.
    - Lower-bounds what each sibling $c_j$ must spend.

    #pause
    #v(8pt)
    *2. Top-down budgets (fixed limit $L$):*
    - $"budget"(c)$ = largest subterm size from $c$ that can appear in a size-$<= L$ term at `root`:
    $ "budget"("root") = L $
    $ "cand"(c_i) = "budget"(p) - 1 - sum_(j != i) "min"(c_j) $
    - Max over parents. Unreachable classes and oversized nodes are omitted.
  ],
  [
    #align(center)[
      #diagram(
        spacing: (13mm, 15mm),
        node-stroke: 1pt + navy,
        edge-stroke: 1pt + slate,
        node(
          (0.5, 0),
          [`root` \ `budget = 6`],
          fill: accent-light,
          stroke: 1pt + accent,
          corner-radius: 5pt,
          inset: 6pt,
          name: <r>,
        ),
        node(
          (0.5, 1),
          [`+(A, B)` \ costs `1` $arrow$ `5` left],
          fill: bg-code,
          stroke: 0.8pt + slate,
          corner-radius: 4pt,
          inset: 5pt,
          name: <op>,
        ),
        node(
          (0, 2),
          [`A` (`min = 1`) \ *`budget = 2`*],
          fill: teal-light,
          stroke: 1pt + teal,
          corner-radius: 5pt,
          inset: 5pt,
          name: <a>,
        ),
        node(
          (1, 2),
          [`B` (`min = 3`) \ *`budget = 4`*],
          fill: teal-light,
          stroke: 1pt + teal,
          corner-radius: 5pt,
          inset: 5pt,
          name: <b>,
        ),
        edge(<r>, <op>, "->"),
        edge(
          <op>,
          <a>,
          "->",
          label: [$5 - 3$],
          label-side: left,
          label-sep: 5pt,
        ),
        edge(
          <op>,
          <b>,
          "->",
          label: [$5 - 1$],
          label-side: right,
          label-sep: 5pt,
        ),
      )
    ]
  ],
)

---

== Baseline Whole-Graph Counting Algorithm

#grid(
  columns: (1.12fr, 0.88fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def count_whole(
      egraph: EGraph, root: Id, L: int
    ) -> dict[Id, Hist]:
      min_sz = compute_min_sizes(egraph)
      budget = top_down_budgets(egraph, root, min_sz, L)
      whole = defaultdict(dict)
      for s in range(1, L + 1):
        for c, bud in budget.items():
          if s <= bud:
            whole[c][s] = sum(
              convolve(whole, n.children, s - 1)
              for n in egraph[c]
            )
      return whole
    ```
  ],
  [
    #pause
    - *Single sweep:* each `(c, s)` is computed once, reading only sizes $< s$.
    - *Scoped:* unreachable classes are omitted from `budget`. Class `c` is only computed for `s <= bud`.
    #v(6pt)
    #callout(color: accent, bg: accent-light)[
      Exact and cycle-safe, but requires knowing the size limit $L$ upfront.
    ]
  ],
)
