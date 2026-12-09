#import "../theme.typ": *

= Frontier-Specific Memory Optimizations

== Opt 3 Motivation: Eliminating the Match Fixpoint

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
      table.header([], [*Naive*], [*Opt 3*]),
      [*`prev` storage*],
      [Full `EGraph` clone],
      [`PrevSnapshot` (`4 B/node` owner array)],

      [*Matching*],
      [Hash all `prev` nodes + `match_fixpoint`],
      [Read `curr`'s raw-node prefix directly],

      [*`joint` key*], [`(c, pc)`], [`pc` alone (`c` is unique)],
    )
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      *Goal:* drop the `prev` clone, global `prev_idx`, and `match_fixpoint`.
    ]
  ],
)

---

== Opt 3: prev-Class Refinement & PrevSnapshot

*Invariant:* Every `prev` class $p c$ merges into a *unique* `curr` class $c$ $arrow$ key $"joint"$ by $p c$ alone:
$
  "joint"(p c, s) = sum_(n in "live"(p c)) thick sum_(s_1 + dots + s_k = s - 1) thick product_(i=1)^k "joint"(p c_i, s_i)
$

#v(6pt)
- *`PrevSnapshot` (`4 B/node`):* stores only `raw_id -> prev owner`. The `prev` e-nodes are already in `curr`'s append-only raw-node prefix.
- *Liveness filter:* keep only `prev` nodes still in `curr[c]`#footnote[Pruning analyses (e.g. constant folding `(* x 0) -> 0`) can drop `prev` non-leaves, so `prev` $cancel(subset.eq)$ `curr`. Binary search in sorted `curr[c]` prevents $"joint" > "whole"$ underflow.].

#pause
#v(6pt)
#callout(color: amber, bg: amber-light)[
  *Remaining issue:* materializing `prev_nodes` for every class upfront still allocates nodes for classes A\* never pops (like oversized `B`).
]

---

== Opt 4: Lazy Node Materialization

#grid(
  columns: (1.14fr, 0.86fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def on_activate(
      c: Id, pending: dict[Id, list[int]],
      prev: PrevSnapshot, curr: EGraph,
      prev_nodes: dict[PrevId, list[ENode]],
      cover: dict[Id, set[PrevId]],
    ):
      # Runs once when A* pops c (frees index list)
      for raw_id in pending.pop(c, []):
        node = curr.raw_nodes[raw_id]
        if is_live_in(node, curr[c]):
          pc = prev.find(raw_id)
          prev_nodes[pc].append(node)
          cover[c].add(pc)
    ```
  ],
  [
    #pause
    - *Upfront:* group `prev` raw indices by `curr.find(raw_id)` into `pending[c]` (integers only).
    - *On first A\* pop:* `on_activate` pops `pending[c]`, filters live nodes, and populates `prev_nodes[pc]` and `cover[c]` (sorted and deduped).
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      *Goal:* keep `prev_nodes` allocation proportional to Opt 2's active classes, not all of `prev`.
    ]
  ],
)

---

== Opt 5 Motivation: Duplicate Work on Unchanged Subgraphs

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
      [*Without Opt 5*],
      [`whole[A]` *+* `joint[A_p]` \ *+* `prev` e-nodes (duplicated work)],
      [Always $0$],

      [*With $U$*],
      [*`whole[A]` only* \ (parents read `whole[A]`)],
      [Skipped ($equiv 0$)],
    )
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      *Goal:* compute only `whole[c]` for unchanged classes and skip `joint` and `prev_nodes`.
    ]
  ],
)

---

== Opt 5: Skipping Unchanged Classes ($U$)

#grid(
  columns: (1.05fr, 0.95fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def compute_unchanged(
      prev: PrevSnapshot, curr: EGraph
    ):
      changed = {
        c for c in reachable
        if prev_owners(c) != 1 or has_new_nodes(c)
      }
      queue = deque(changed)
      while queue:
        for p in parents[queue.popleft()]:
          if p not in changed:
            changed.add(p)
            queue.append(p)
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

```python
def optimized_frontier(prev: PrevSnapshot, curr: EGraph, root: Id, target: int):
  U = compute_unchanged(prev, curr)           # Opt 5: skip joint & prev_nodes on U
  if root in U: return {}, {}, 0
  pending = prev_indices_by_class(prev, curr) # Opt 4: group prev indices lazily
  min_sz = compute_min_sizes(curr)
  heap, ctx_cost, active = [(min_sz[root], 0, root)], {}, []
  whole, joint = defaultdict(dict), defaultdict(dict)
  prev_nodes, cover = defaultdict(list), defaultdict(set)
  for L in count(min_sz[root]):
    for c in activate_up_to(L, heap, ctx_cost): # Opt 1+2: A* pops only needed (c, s)
      active.append(c)
      if c not in U:
        on_activate(c, pending, prev, curr, prev_nodes, cover) # Opt 4: materialize
    for c in sorted(active, key=ctx_cost.get, reverse=True):
      s = L - ctx_cost[c]
      whole[c][s] = step_whole(curr[c], whole, s)
      if c not in U:
        for pc in cover[c]:
          joint[pc][s] = step_joint(prev_nodes[pc], joint, whole, U, s)
    if total_novel(whole, joint, cover, root, L) >= target:
      return whole, joint, L
```
