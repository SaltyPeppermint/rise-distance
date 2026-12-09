#import "../theme.typ": *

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
    def activate_up_to(
      L: int, heap: list[tuple[int, int, Id]],
      ctx_cost: dict[Id, int],
    ):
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
