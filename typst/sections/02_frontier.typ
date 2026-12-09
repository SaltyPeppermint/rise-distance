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
      - `prev`: `A_p={a}`, `B_p={b}`, `R_p={Add(A_p, B_p)}`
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
        [*`prev`* \ `R_p: Add(A_p, B_p)`],
        fill: bg-code,
        stroke: 1pt + slate,
        corner-radius: 5pt,
        inset: 5pt,
        name: <rp>,
      ),
      node(
        (0, 1.15),
        [`A_p: {a}`],
        fill: bg-code,
        stroke: 1pt + slate,
        corner-radius: 5pt,
        inset: 5pt,
        name: <a>,
      ),
      node(
        (1, 1.15),
        [`B_p: {b}`],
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

== Finding Shared Productions: The Match Fixpoint

To count $"joint"(c, p c, s)$, we find which `curr` e-nodes can build terms that also exist in `prev`.

#v(4pt)
#grid(
  columns: (1.0fr, 1.0fr),
  column-gutter: 14pt,
  align: (left + horizon, center + horizon),
  [
    - *Match:* a `curr` node $f(c_1, dots, c_k) in c$ with `prev` child classes $(p c_1, dots, p c_k)$ such that $f(p c_1, dots, p c_k)$ exists in `prev` class $p c$.
    - *Bottom-up fixpoint:* track `cover[c]` = `prev` classes sharing a term with $c$:
      1. *Seed* leaves via `prev`'s hashcons index `prev_idx`.
      2. *Propagate:* test each tuple in $product_i "cover"[c_i]$ against `prev_idx`.
      3. *Repeat* until no new match is added (handles cycles).
    #v(4pt)
    #callout(title: "Joint DP over Matches", color: accent, bg: accent-light)[
      Each match $(f(c_1, dots, c_k), (p c_1, dots, p c_k)) in "matches"[c, p c]$ convolves child states `(c_i, pc_i)` at budget $s - 1$.
    ]
  ],
  [
    #pause
    #text(size: 12.5pt, weight: "bold", fill: navy)[
      Translating `R: Add(M, M)` with `cover[M] = {A_p, B_p}`
    ]
    #v(4pt)
    #diagram(
      spacing: (2.5mm, 13mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (1.5, 0),
        text(
          size: 12pt,
        )[#text(weight: "bold", fill: navy)[`curr`] \ `R: Add(M, M)`],
        fill: accent-light,
        stroke: 1pt + accent,
        corner-radius: 5pt,
        inset: 5pt,
        name: <r>,
      ),
      node(
        (0, 1.15),
        text(size: 9.5pt)[`Add(A_p, A_p)` \ #text(fill: rose)[miss]],
        fill: rose-light,
        stroke: (paint: rose, thickness: 0.9pt, dash: "dashed"),
        corner-radius: 4pt,
        inset: 3.5pt,
        name: <aa>,
      ),
      node(
        (1, 1.15),
        text(size: 9.5pt)[#text(
            weight: "bold",
            fill: navy,
          )[`Add(A_p, B_p)`] \ #text(weight: "bold", fill: teal)[hit]],
        fill: teal-light,
        stroke: 1.2pt + teal,
        corner-radius: 4pt,
        inset: 3.5pt,
        name: <ab>,
      ),
      node(
        (2, 1.15),
        text(size: 9.5pt)[`Add(B_p, A_p)` \ #text(fill: rose)[miss]],
        fill: rose-light,
        stroke: (paint: rose, thickness: 0.9pt, dash: "dashed"),
        corner-radius: 4pt,
        inset: 3.5pt,
        name: <ba>,
      ),
      node(
        (3, 1.15),
        text(size: 9.5pt)[`Add(B_p, B_p)` \ #text(fill: rose)[miss]],
        fill: rose-light,
        stroke: (paint: rose, thickness: 0.9pt, dash: "dashed"),
        corner-radius: 4pt,
        inset: 3.5pt,
        name: <bb>,
      ),
      node(
        (1, 2.35),
        text(
          size: 11.5pt,
        )[#text(weight: "bold", fill: navy)[`prev` class `R_p`] \ `matches[R, R_p]`],
        fill: teal-light,
        stroke: 1.2pt + teal,
        corner-radius: 5pt,
        inset: 5pt,
        name: <rp>,
      ),
      edge(<r>, <aa>, "-->", stroke: 0.8pt + muted),
      edge(<r>, <ab>, "->", stroke: 1.1pt + teal),
      edge(<r>, <ba>, "-->", stroke: 0.8pt + muted),
      edge(<r>, <bb>, "-->", stroke: 0.8pt + muted),
      edge(
        <ab>,
        <rp>,
        "->",
        stroke: 1.1pt + teal,
        label: text(size: 10.5pt)[`prev_idx`],
        label-side: right,
        label-sep: 4pt,
      ),
    )
    #v(4pt)
    #text(size: 12pt, fill: slate)[
      1 of 4 child tuples matches `prev` $arrow$ `cover[R] = {R_p}`.
    ]
  ],
)

---

== Match Fixpoint: Pseudocode & Worked Trace

#grid(
  columns: (1.16fr, 0.84fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def match_fixpoint(
      curr: EGraph, prev_idx: dict[ENode, PrevId]
    ) -> tuple[
      dict[tuple[Id, PrevId], set[Match]],
      dict[Id, set[PrevId]],
    ]:
      cover = defaultdict(set)    # c -> {pc}
      matches = defaultdict(set)  # (c, pc) -> {(n, pcs)}
      changed = True
      while changed:
        changed = False
        for c in curr.classes:
          for n in curr[c]:
            child_covers = [cover[ch] for ch in n.children]
            for pcs in product(*child_covers):
              pc = prev_idx.get(n.with_children(pcs))
              if pc is None: continue
              if (n, pcs) not in matches[c, pc]:
                matches[c, pc].add((n, pcs))
                cover[c].add(pc)
                changed = True
      return matches, cover
    ```
  ],
  [
    #pause
    #callout(
      title: "Trace: Add(a, b) after union(a, b)",
      color: teal,
      bg: teal-light,
    )[
      - *Pass 1 (leaves):* `a` $arrow$ `A_p`, `b` $arrow$ `B_p` \
        `cover[M] = {A_p, B_p}` (`product()` yields `()`)
      - *Pass 2 (internal):* `Add(M, M)` tests `{A_p, B_p} × {A_p, B_p}`; only `Add(A_p, B_p)` $arrow$ `R_p` hits `prev_idx` \
        `cover[R] = {R_p}`
      - *Pass 3:* no new matches $arrow$ *terminates*.
    ]
    #pause
    #v(6pt)
    #callout(
      title: "Cost (Motivating Opt 2)",
      color: rose,
      bg: rose-light,
    )[
      Requires hashing *all* `prev` e-nodes upfront and scanning Cartesian products across the whole graph.
    ]
  ],
)

---

== Naive Frontier Algorithm

```python
def naive_frontier(
  prev: EGraph, curr: EGraph, root: Id, target: int
) -> tuple[dict[Id, Hist], dict[tuple[Id, PrevId], Hist], int]:
  # 1. Eager global index + match fixpoint
  prev_idx = {n: pc for pc in prev for n in prev[pc]}
  matches, cover = match_fixpoint(curr, prev_idx)
  whole, joint = defaultdict(dict), defaultdict(dict)
  # 2. Eagerly count EVERY class at EVERY size
  for s in count(1):
    for c in curr.classes:
      whole[c][s] = step_whole(curr[c], whole, s)
      for pc in cover[c]:
        joint[c, pc][s] = step_joint(matches[c, pc], joint, s)
    if total_novel(whole, joint, cover, root, s) >= target:
      return whole, joint, s
```

#pause
#v(6pt)
#callout(
  title: "Worked Example 2: Add(a, b) after union(a, b)",
  color: teal,
  bg: teal-light,
)[
  `M (s=1)`: `whole=2`, `joint={A_p:1, B_p:1}` $arrow$ `novel=0` #h(16pt)
  `R (s=3)`: `whole=4`, `joint={R_p:1}` $arrow$ *`novel=3`*.
]

---

== Three Memory Bottlenecks of the Baseline

#v(6pt)
#callout(
  title: "1. Eager, Unscoped DP  →  Opt 1",
  color: rose,
  bg: rose-light,
)[
  Computes `whole` and `joint` for *every* class at *every* size up to $s^*$, including unreachable classes and subterms too large to fit under `root`.
]
#pause
#v(8pt)
#callout(
  title: "2. Eager prev Indexing & Match Fixpoint  →  Opt 2",
  color: rose,
  bg: rose-light,
)[
  Hashes *all* `prev` e-nodes upfront and scans Cartesian products over `cover` across the entire graph, even for classes never visited.
]
#pause
#v(8pt)
#callout(
  title: "3. Duplicate Work on Unchanged Subgraphs  →  Opt 3",
  color: rose,
  bg: rose-light,
)[
  Stores `whole`, `joint`, and `prev` matches for subgraphs that did not change between `prev` and `curr`, where `novel` is identically $0$.
]
