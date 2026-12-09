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
      title: "Invariant (Rebuilt E-Graph)",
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

== Match Fixpoint: Pseudocode

```python
def match_fixpoint(curr: EGraph, prev_idx: dict[ENode, PrevId]):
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

#pause
#v(6pt)
#callout(
  title: "Cost (Motivating Opt 3)",
  color: rose,
  bg: rose-light,
)[
  Requires hashing *all* `prev` e-nodes upfront and scanning Cartesian products across the whole graph.
]

---

== Naive Frontier Algorithm

```python
def naive_frontier(prev: EGraph, curr: EGraph, root: Id, target: int):
  prev_idx = {n: pc for pc in prev for n in prev[pc]}
  matches, cover = match_fixpoint(curr, prev_idx)
  min_sz = compute_min_sizes(curr)
  heap, ctx_cost, active = [(min_sz[root], 0, root)], {}, []
  whole, joint = defaultdict(dict), defaultdict(dict)
  for L in count(min_sz[root]):
    active.extend(activate_up_to(L, heap, ctx_cost)) # Opt 1+2: A* activation
    for c in sorted(active, key=ctx_cost.get, reverse=True):
      s = L - ctx_cost[c]
      whole[c][s] = step_whole(curr[c], whole, s)
      for pc in cover[c]:
        joint[c, pc][s] = step_joint(matches[c, pc], joint, s)
    if total_novel(whole, joint, cover, root, L) >= target:
      return whole, joint, L
```

#pause
#v(6pt)
#callout(color: teal, bg: teal-light)[
  *Shared Opt 1 & 2:* Context-cost A\* activation works the same way for frontier counting. Both `whole` and `joint` step in the same decreasing-`ctx_cost` pass.
]

---

== Frontier-Specific Memory Bottlenecks

With Opt 1 & 2 in place, two frontier-specific bottlenecks remain:

#v(8pt)
#callout(
  title: "1. Eager prev Indexing & Match Fixpoint  →  Opt 3 & Opt 4",
  color: rose,
  bg: rose-light,
)[
  Clones `prev`, hashes all `prev` e-nodes upfront, and scans Cartesian products over `cover` for all classes, including ones A\* never visits.
]
#pause
#v(10pt)
#callout(
  title: "2. Duplicate Work on Unchanged Subgraphs  →  Opt 5",
  color: rose,
  bg: rose-light,
)[
  Stores `whole`, `joint`, and `prev` matches for unchanged subgraphs where `novel` is always $0$.
]
