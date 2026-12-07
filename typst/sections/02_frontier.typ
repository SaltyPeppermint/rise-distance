#import "../theme.typ": *

= Novel Frontier Analysis (Baseline Model)

== Why Marking "New E-Nodes" Fails

*Novel term:* a term $t$ absent from *all* classes of the previous e-graph (`prev`).

#v(6pt)
#grid(
  columns: (1.05fr, 0.95fr),
  column-gutter: 16pt,
  align: (left + horizon, center + horizon),
  [
    #callout(
      title: "Pitfall: Unions Create Novel Terms from Old Nodes",
      color: rose,
      bg: rose-light,
    )[
      - `prev`: `A={a}`, `B={b}`, `R_p={Add(A, B)}`
      - `curr`: `union(a, b)` $arrow$ `M={a, b}`, `R={Add(M, M)}`
      - *0 new e-nodes*, yet *3 novel terms*: `Add(a,a)`, `Add(b,a)`, `Add(b,b)`!
    ]
    #pause
    #v(8pt)
    #callout(
      title: "Key Invariant (Rebuilt E-Graph)",
      color: teal,
      bg: teal-light,
    )[
      Previous-class membership is *unique*: each term $t$ belongs to $<= 1$ `prev` class.
    ]
  ],
  [
    #meanwhile
    #diagram(
      spacing: (10mm, 11mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0.5, 0),
        [*`prev`* \ `R_p: Add(A, B)`],
        fill: bg-code,
        stroke: 1pt + slate,
        corner-radius: 5pt,
        inset: 5pt,
        name: <rp>,
      ),
      node(
        (0, 1.15),
        [`A: {a}`],
        fill: bg-code,
        stroke: 1pt + slate,
        corner-radius: 5pt,
        inset: 5pt,
        name: <a>,
      ),
      node(
        (1, 1.15),
        [`B: {b}`],
        fill: bg-code,
        stroke: 1pt + slate,
        corner-radius: 5pt,
        inset: 5pt,
        name: <b>,
      ),
      edge(<rp>, <a>, "->"),
      edge(<rp>, <b>, "->"),

      node(
        (3.35, 0),
        [*`curr`* \ `R: Add(M, M)`],
        fill: teal-light,
        stroke: 1pt + teal,
        corner-radius: 5pt,
        inset: 5pt,
        name: <rc>,
      ),
      node(
        (3.35, 1.15),
        [`M: {a, b}`],
        fill: amber-light,
        stroke: 1pt + amber,
        corner-radius: 5pt,
        inset: 5pt,
        name: <m>,
      ),
      edge(<rc>, <m>, "->", bend: -28deg),
      edge(<rc>, <m>, "->", bend: 28deg),
      edge(
        <rp>,
        <rc>,
        "-->",
        stroke: 1pt + accent,
        label: text(size: 10.5pt)[`union(a,b)`],
        label-sep: 5pt,
      ),
    )
  ],
)

---

== Exact Decomposition: Partitioning by prev Class

Non-novel terms of class $c$ partition *disjointly* by `prev` class $p c$:

$
  "whole"(c, s) &= lr(| { t "of size" s "extractable from" c } |) \
  "joint"(c, p c, s) &= lr(| { t "of size" s "extractable from" c mid(|) t in p c } |) \
  "novel"(c, s) &= "whole"(c, s) - sum_(p c) "joint"(c, p c, s)
$

#pause
#v(10pt)
#align(center)[
  #grid(
    columns: (1.1fr, 1.1fr, 0.5fr, 1.4fr),
    column-gutter: 3pt,
    block(
      width: 100%,
      fill: accent-light,
      stroke: 1pt + accent,
      radius: 4pt,
      inset: 7pt,
      align(center)[`joint(c, pc₁, s)`],
    ),
    block(
      width: 100%,
      fill: accent-light,
      stroke: 1pt + accent,
      radius: 4pt,
      inset: 7pt,
      align(center)[`joint(c, pc₂, s)`],
    ),
    block(
      width: 100%,
      fill: bg-code,
      stroke: (dash: "dashed", paint: slate),
      radius: 4pt,
      inset: 7pt,
      align(center)[$dots$],
    ),
    block(
      width: 100%,
      fill: teal-light,
      stroke: 1.2pt + teal,
      radius: 4pt,
      inset: 7pt,
      align(center)[*`novel(c, s)`*],
    ),
  )
]
#v(4pt)
- *Pointwise histogram subtraction:* subtract each `joint` histogram from `whole[c]` per size $s$.

---

== Naive Frontier Algorithm & Its Bottlenecks

#grid(
  columns: (1.16fr, 0.84fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def naive_frontier(prev, curr, root, target):
      # 1. Eager global index + match fixpoint
      idx = {n: pc for pc in prev for n in prev[pc]}
      matches = match_fixpoint(curr, idx)
      # 2. Eagerly count EVERY class at EVERY size
      for s in count(1):
        for c in curr.classes:
          whole[c][s] = step_whole(c, s)
          for pc in prev_classes(c):
            joint[c, pc][s] = step_joint(matches[c, pc], s)
        if total_novel(root, s) >= target:
          return whole, joint, s
    ```
  ],
  [
    #pause
    #callout(
      title: "Worked Example 2: Add(a, b) after union(a, b)",
      color: teal,
      bg: teal-light,
    )[
      `M (s=1)`: `whole=2`, `joint={A:1, B:1}` $arrow$ `novel=0` \
      `R (s=3)`: `whole=4`, `joint={R_p:1}` $arrow$ *`novel=3`*.
    ]
    #pause
    #v(6pt)
    #callout(title: "Three Memory Bottlenecks", color: rose, bg: rose-light)[
      1. *Eager, unscoped DP* (oversized & unreachable)
      2. *Eager `prev` indexing* (all `prev` nodes upfront)
      3. *Unchanged subgraphs* (duplicate `whole` & `joint`)
    ]
  ],
)
