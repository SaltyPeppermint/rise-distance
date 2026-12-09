#import "../theme.typ": *

= Memory-Saving Exact Optimizations

== Opt 1 Motivation: Only Count What Can Reach the Root

#grid(
  columns: (0.95fr, 1.05fr),
  column-gutter: 16pt,
  align: (center + horizon, left + horizon),
  [
    #diagram(
      spacing: (14mm, 11mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0.65, 0),
        [*`root`* \ ($s^* = 5$)],
        fill: accent-light,
        stroke: 1.1pt + accent,
        corner-radius: 5pt,
        inset: 5pt,
        name: <r>,
      ),
      node(
        (0, 1.15),
        [*`A`* \ `min = 1`],
        fill: teal-light,
        stroke: 1.1pt + teal,
        corner-radius: 5pt,
        inset: 5pt,
        name: <a>,
      ),
      node(
        (1.3, 1.15),
        [*`B`* \ `min = 50`],
        fill: amber-light,
        stroke: (paint: amber, thickness: 1pt, dash: "dashed"),
        corner-radius: 5pt,
        inset: 5pt,
        name: <b>,
      ),
      node(
        (1.3, 2.5),
        [Big subgraph \ (never visited)],
        fill: bg-code,
        stroke: (paint: slate, thickness: 0.9pt, dash: "dashed"),
        corner-radius: 5pt,
        inset: 5pt,
        name: <sub>,
      ),
      node(
        (0, 2.5),
        [*`Z`* \ (unreachable)],
        fill: rose-light,
        stroke: (paint: rose, thickness: 1pt, dash: "dashed"),
        corner-radius: 5pt,
        inset: 5pt,
        name: <z>,
      ),
      edge(<r>, <a>, "->", label: [`f`], label-side: left),
      edge(
        <r>,
        <b>,
        "-->",
        stroke: 1pt + amber,
        label: [`g`],
        label-side: right,
      ),
      edge(<b>, <sub>, "-->", stroke: 1pt + slate),
    )
  ],
  [
    #pause
    *DP table cells (`class × size`) up to stopping size $s^* = 5$:*
    #v(4pt)
    #table(
      columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
      align: (left, center, center, center, center, center),
      inset: 5pt,
      stroke: 0.6pt + border,
      fill: (x, y) => {
        if y == 0 { bg-code } else if y == 1 and x >= 2 { teal-light } else if (
          y == 2 and x >= 1 and x <= 4
        ) { teal-light } else if y == 2 and x == 5 { rose-light } else if (
          y == 3 and x >= 1
        ) { amber-light } else if y == 4 and x >= 1 { rose-light } else {
          white
        }
      },
      table.header([*Class*], [$s=1$], [$s=2$], [$s=3$], [$s=4$], [$s=5$]),
      [`root`], [—], [*✓*], [*✓*], [*✓*], [*✓*],
      [`A`], [*✓*], [*✓*], [*✓*], [*✓*], text(fill: rose)[×],
      [`B` + sub],
      text(fill: amber)[×],
      text(fill: amber)[×],
      text(fill: amber)[×],
      text(fill: amber)[×],
      text(fill: amber)[×],

      [`Z`],
      text(fill: rose)[×],
      text(fill: rose)[×],
      text(fill: rose)[×],
      text(fill: rose)[×],
      text(fill: rose)[×],
    )
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      *Goal:* expand only the teal *✓* cells, skipping unreachable `Z` and oversized `B`.
    ]
  ],
)

---

== Opt 1a: Context Cost (Limit-Independent Budgets)

*Context cost* $"ctx_cost"(c)$: min AST nodes *outside* $c$ to reach `root`.

#v(4pt)
#grid(
  columns: (1.08fr, 0.92fr),
  column-gutter: 16pt,
  align: (left + horizon, center + horizon),
  [
    - *Shortest path from `root`* with edge weights:
      $ w(p arrow c_i) = 1 + sum_(j != i) "min"(c_j) >= 1 $
    - *Max subterm size:* at any root size $L$, a subterm from $c$ has size at most
      $ s_c = L - "ctx_cost"(c) $
    - *Activation size:* the smallest root size that can contain a subterm from $c$ is
      $ L_0 (c) = "ctx_cost"(c) + "min"(c) $
    #v(4pt)
    #callout(color: teal, bg: teal-light)[
      To avoid scanning the whole graph upfront, we want to discover classes *in increasing order of $L_0 (c)$*.
    ]
  ],
  [
    #align(center)[
      #diagram(
        spacing: (11mm, 13mm),
        node-stroke: 1pt + navy,
        edge-stroke: 1pt + slate,
        node(
          (0.5, 0),
          [`root` \ `ctx_cost = 0, L₀ = 5`],
          fill: accent-light,
          stroke: 1pt + accent,
          corner-radius: 5pt,
          inset: 6pt,
          name: <r>,
        ),
        node(
          (0.5, 1),
          [`+(A, B)` \ `min = 5`],
          fill: bg-code,
          stroke: 0.8pt + slate,
          corner-radius: 4pt,
          inset: 5pt,
          name: <op>,
        ),
        node(
          (0, 2),
          [`A` (`min = 1`) \ *`ctx_cost = 4, L₀ = 5`*],
          fill: teal-light,
          stroke: 1pt + teal,
          corner-radius: 5pt,
          inset: 5pt,
          name: <a>,
        ),
        node(
          (1, 2),
          [`B` (`min = 3`) \ *`ctx_cost = 2, L₀ = 5`*],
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
          label: [$w = 4$],
          label-side: left,
          label-sep: 5pt,
        ),
        edge(
          <op>,
          <b>,
          "->",
          label: [$w = 2$],
          label-side: right,
          label-sep: 5pt,
        ),
      )
    ]
  ],
)

---

== Opt 1b: Demand-Driven Activation via A\*

Resumable A\* from `root` with path cost $g(c) = "ctx_cost"(c)$ and heuristic $h(c) = "min"(c)$ gives priority $L_0 (c) = g(c) + h(c)$:

#v(4pt)
#grid(
  columns: (0.95fr, 1.05fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    *Why A\*:*
    - Activates classes in exact $L_0 (c)$ order, never visiting $L_0 > s^*$.
    - Unlike Dijkstra on `ctx_cost`, skips oversized classes near `root` ($"ctx_cost"=1, "min"=100$).

    #v(6pt)
    *Why it is valid (and free):*
    - $h(c) = "min"(c)$ is already computed for edge weights.
    - $h$ is consistent#footnote[$"min"(p) <= w(p arrow c_i) + "min"(c_i)$, so the first pop finalizes $"ctx_cost"(c)$ even with cycles.], so the first pop is optimal.
  ],
  [
    #pause
    ```python
    def activate_up_to(L, heap, ctx_cost):
      newly_active = []
      while heap and heap[0][0] <= L:
        _, g, c = heappop(heap)
        if c in ctx_cost: continue
        ctx_cost[c] = g
        newly_active.append(c)
        relax_children(c, g, heap)
      return newly_active
    ```
  ],
)

---

== Opt 2 Motivation: Cost of a Global prev Index

#grid(
  columns: (0.94fr, 1.06fr),
  column-gutter: 16pt,
  align: (center + horizon, left + horizon),
  [
    #text(
      size: 13pt,
      weight: "bold",
      fill: navy,
    )[`curr` union-find over `prev` classes]
    #v(4pt)
    #diagram(
      spacing: (10mm, 12mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      // Active curr root M
      node(
        (0.5, 0),
        [*`M`* \ #text(size: 12pt, fill: slate)[(active root)]],
        fill: teal-light,
        stroke: 1.1pt + teal,
        corner-radius: 5pt,
        inset: 5pt,
        name: <m>,
      ),
      node(
        (0, 1.1),
        [`A_p`],
        fill: bg-code,
        stroke: 0.9pt + slate,
        corner-radius: 4pt,
        inset: 5pt,
        name: <ap>,
      ),
      node(
        (1, 1.1),
        [`B_p`],
        fill: bg-code,
        stroke: 0.9pt + slate,
        corner-radius: 4pt,
        inset: 5pt,
        name: <bp>,
      ),
      node(
        (0, 2.1),
        [`C_p`],
        fill: bg-code,
        stroke: 0.9pt + slate,
        corner-radius: 4pt,
        inset: 5pt,
        name: <cp>,
      ),
      edge(<ap>, <m>, "->", stroke: 1pt + teal),
      edge(<bp>, <m>, "->", stroke: 1pt + teal),
      edge(<cp>, <ap>, "->", stroke: 1pt + teal),

      // Unvisited curr root B
      node(
        (2.4, 0),
        [*`B`* \ #text(size: 12pt, fill: slate)[(oversized)]],
        fill: amber-light,
        stroke: (paint: amber, thickness: 1pt, dash: "dashed"),
        corner-radius: 5pt,
        inset: 5pt,
        name: <b>,
      ),
      node(
        (1.9, 1.1),
        [`B1_p`],
        fill: bg-code,
        stroke: (paint: slate, thickness: 0.9pt, dash: "dashed"),
        corner-radius: 4pt,
        inset: 5pt,
        name: <b1p>,
      ),
      node(
        (2.9, 1.1),
        [`B2_p`],
        fill: bg-code,
        stroke: (paint: slate, thickness: 0.9pt, dash: "dashed"),
        corner-radius: 4pt,
        inset: 5pt,
        name: <b2p>,
      ),
      edge(<b1p>, <b>, "-->", stroke: 1pt + amber),
      edge(<b2p>, <b>, "-->", stroke: 1pt + amber),
    )
    #v(4pt)
    #text(size: 12pt, fill: slate)[
      Each `prev` class has $<= 1$ parent pointer $arrow$ `curr.find(pc)` reaches one unique canonical `curr` root.
    ]
  ],
  [
    #pause
    #set text(size: 13.5pt)
    #table(
      columns: (auto, 1fr, 1fr),
      inset: 6pt,
      stroke: 0.6pt + border,
      fill: (x, y) => {
        if y == 0 { bg-code } else if x == 1 { rose-light } else if x == 2 {
          teal-light
        } else { white }
      },
      table.header([], [*Naive*], [*Opt 2*]),
      [*Upfront work*],
      [Hash all `prev` e-nodes + `(c, pc)` fixpoint],
      [Group `prev` indices by `curr.find(pc)`],

      [*`joint` key*], [`(c, pc)`], [`pc` alone (`c` is unique)],
      [*Unvisited classes*],
      [Hashed and matched],
      [Indices only (not materialized)],
    )
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      *Goal:* keep `prev` e-node allocation proportional to Opt 1's active classes rather than all of `prev`.
    ]
  ],
)

---

== Opt 2: Lazy Node Materialization & prev-Class Refinement

*Invariant:* Every `prev` class $p c$ merges into a *unique* `curr` class $c$ $arrow$ key $"joint"$ by $p c$ alone:
$
  "joint"(p c, s) = sum_(n in "live"(p c)) thick sum_(s_1 + dots + s_k = s - 1) thick product_(i=1)^k "joint"(p c_i, s_i)
$

#v(4pt)
#grid(
  columns: (1.14fr, 0.86fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def on_activate(c, pending, curr, prev_nodes, cover):
      # Runs once when A* pops c (frees index list)
      for raw_id in pending.pop(c, []):
        node = curr.raw_nodes[raw_id]
        if is_live_in(node, curr[c]):
          pc = prev_class(raw_id)
          prev_nodes[pc].append(node)
          cover[c].add(pc)
    ```
  ],
  [
    #pause
    - *Upfront grouping:* group `prev` node indices by `curr` class#footnote[`prev` e-nodes occupy the prefix of the raw node list. Materialized lists are sorted and deduped.].
    - *Lazy:* materialize `prev` e-nodes *only* on first A\* activation.
    - *Liveness filter:* keep only nodes still in `curr[c]`#footnote[Pruning analyses (e.g. constant folding `(* x 0) -> 0`) can drop `prev` non-leaves, so `prev` $cancel(subset.eq)$ `curr`. Binary search in sorted `curr[c]` prevents $"joint" > "whole"$ underflow.].
  ],
)

---

== Opt 3 Motivation: Duplicate Work on Unchanged Subgraphs

#grid(
  columns: (0.95fr, 1.05fr),
  column-gutter: 16pt,
  align: (center + horizon, left + horizon),
  [
    #diagram(
      spacing: (13mm, 11mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0.65, 0),
        [*`R`* (changed) \ `h(A, M, M)`],
        fill: amber-light,
        stroke: 1.1pt + amber,
        corner-radius: 5pt,
        inset: 5pt,
        name: <r>,
      ),
      node(
        (0, 1.2),
        [*`A`* (unchanged) \ `{a, g(A)}`],
        fill: teal-light,
        stroke: 1.1pt + teal,
        corner-radius: 5pt,
        inset: 5pt,
        name: <a>,
      ),
      node(
        (1.3, 1.2),
        [*`M`* (merged) \ `{b, c}`],
        fill: amber-light,
        stroke: 1.1pt + amber,
        corner-radius: 5pt,
        inset: 5pt,
        name: <m>,
      ),
      node(
        (0, 2.6),
        [Large untouched \ subtree ($in U$)],
        fill: teal-light,
        stroke: (paint: teal, thickness: 1pt, dash: "dashed"),
        corner-radius: 5pt,
        inset: 5pt,
        name: <sub>,
      ),
      edge(<r>, <a>, "->"),
      edge(<r>, <m>, "->"),
      edge(<a>, "->", loop: 180deg, label: [`g`]),
      edge(<a>, <sub>, "-->", stroke: 1pt + teal),
    )
  ],
  [
    #pause
    *What gets stored for `A` in the unchanged set $U$?*
    #v(4pt)
    #table(
      columns: (auto, 1.35fr, 0.75fr),
      inset: 6pt,
      stroke: 0.6pt + border,
      fill: (_, y) => if y == 0 { bg-code } else if y == 1 { rose-light } else {
        teal-light
      },
      table.header([*Approach*], [*Tables Stored*], [*`novel(A, s)`*]),
      [*Without Opt 3*],
      [`whole[A]` *+* `joint[A_p]` \ *+* `prev` e-nodes (duplicated work)],
      [Always $0$],

      [*With $U$*],
      [*`whole[A]` only* \ (parents read `whole[A]`)],
      [Skipped ($equiv 0$)],
    )
  ],
)

---

== Opt 3: Skipping Unchanged Classes ($U$)

#grid(
  columns: (1.05fr, 0.95fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def compute_unchanged(prev, curr):
      changed = {
        c for c in reachable
        if prev_owners(c) != 1 or has_new_nodes(c)
      }
      queue = deque(changed)
      while queue:
        for p in parents[queue.popleft()]:
          if p not in changed:
            changed.add(p); queue.append(p)
      return reachable - changed
    ```
    #v(2pt)
    #text(size: 12.5pt, fill: muted)[
      Checks newly added nodes directly#footnote[Exact even under pruning analyses, whereas comparing node-count cardinality fails.].
    ]
  ],
  [
    #pause
    #callout(
      title: "Exactness (Induction on Size s)",
      color: teal,
      bg: teal-light,
    )[
      For all $c in U$ (even *cyclic* subgraphs#footnote[$U$ is a greatest fixpoint (coinductive): propagating *changed* upward handles cycles without getting stuck.]):
      - $"novel"(c, s) = 0$
      - $"joint"(p c, s) = "whole"(c, s)$ for $c$'s unique `prev` owner $p c$
    ]
    #v(6pt)
    #callout(title: "Memory Savings", color: accent, bg: accent-light)[
      - `root` $in U$ $arrow$ return 0 novel terms without running DP.
      - $c in U$ $arrow$ store *only `whole[c]`* (parents read it directly).
    ]
  ],
)

---

== Putting It Together: Optimized Frontier Analysis

#grid(
  columns: (1.36fr, 0.64fr),
  column-gutter: 12pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def optimized_frontier(prev, curr, root, target):
      U = compute_unchanged(prev, curr)             # Opt 3
      if root in U: return {}, {}, 0                # Opt 3
      pending = prev_indices_by_class(prev, curr)   # Opt 2
      min_sz = compute_min_sizes(curr)
      heap, ctx_cost, active = [(min_sz[root], 0, root)], {}, []
      whole, joint = defaultdict(dict), defaultdict(dict)
      prev_nodes, cover = defaultdict(list), defaultdict(set)
      for L in count(min_sz[root]):
        for c in activate_up_to(L, heap, ctx_cost): # Opt 1
          active.append(c)
          if c not in U:                            # Opt 3
            on_activate(c, pending, curr, prev_nodes, cover)
        for c in sorted(active, key=ctx_cost.get, reverse=True):
          s = L - ctx_cost[c]                       # Opt 1
          whole[c][s] = step_whole(curr[c], whole, s)
          if c not in U:                            # Opt 3
            for pc in cover[c]:
              joint[pc][s] = step_joint(
                prev_nodes[pc], joint, whole, U, s
              )
        if total_novel(whole, joint, cover, root, L) >= target:
          return whole, joint, L
    ```
  ],
  [
    #callout(color: teal, bg: teal-light)[
      *Three optimizations composed:*
      - *Opt 1 (A\*):* pops and steps only the needed `(c, s)` pairs.
      - *Opt 2 (Lazy):* materializes `prev` nodes only on first pop.
      - *Opt 3 ($U$):* skips `joint` and `prev` nodes on unchanged subgraphs.
    ]
  ],
)

---

== Worked Example 3: All Three Optimizations Together

*Setup* (`target = 6` novel terms):
- `prev`: `A_p={a, g(A_p)}` (cyclic), `B_p={b}`, `C_p={c}`, `R_p={h(A_p, B_p, C_p)}`
- `curr`: `union(b, c)` $arrow$ `A={a, g(A)}` (*$in U$*), `M={b, c}`, `R={h(A, M, M)}`

#v(4pt)
*Context costs:* `R: ctx_cost=0`, `A: ctx_cost=3`, `M: ctx_cost=3` (all $L_0 = 4$). #h(6pt) `A` $in U$ $arrow$ `R_p` reads `whole[A]` directly.

#pause
#v(4pt)
#table(
  columns: (auto, 1.15fr, 1.25fr, auto),
  inset: 6pt,
  stroke: 0.6pt + border,
  fill: (_, y) => if y == 0 { bg-code } else { white },
  table.header(
    [$L$],
    [*`whole` DP* (`ctx_cost` $3 arrow 0$)],
    [*`joint` DP* (`M`, `R` only)],
    [*`novel(R, L)`*],
  ),
  [4],
  [`A[1]=1` ($in U$), `M[1]=2` \ $S_1(2)=4$, `R[4]=4`],
  [`B_p[1]=1`, `C_p[1]=1` \ $S_1^"joint" (2)=1$, `R_p[4] = A[1]·1 = 1`],
  [*3*],

  [5],
  [`A[2]=1` ($in U$), `M[2]=0` \ $S_1(3)=0$, `R[5]=4`],
  [`B_p[2]=0`, `C_p[2]=0` \ $S_1^"joint" (3)=0$, `R_p[5] = A[2]·1 = 1`],
  [*3* (total *6*)],
)
#v(2pt)
#text(size: 13pt, fill: slate)[
  Stops at $L = 5$. Only layers up to $s = L - "ctx_cost"(c)$ are computed, and `joint` is skipped for cyclic `A`.
]
