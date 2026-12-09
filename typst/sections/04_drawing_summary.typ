#import "../theme.typ": *

= Exact-Size Drawing & Optimizations

== Naive Exact-Size Drawing (Whole & Frontier)

#grid(
  columns: (1.15fr, 0.85fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def draw(
      state: State, size: int, cursor: Cursor, rng: Rng
    ) -> AST:
      # 1. Materialize & pick feasible production
      branches = list(feasible_branches(state, size))
      b = pick(branches, cursor, rng)
      cursor.step(b.key)  # advances pre-order trie
      # 2. Split budget (size - 1) across children
      rem, children = size - 1, []
      for i, ch in enumerate(b.child_states):
        s_i = pick_size(ch, b.suffix[i], rem, cursor, rng)
        cursor.step(s_i)
        children.append(draw(ch, s_i, cursor, rng))
        rem -= s_i
      return AST(b.op, children)
    ```
  ],
  [
    #pause
    *Without-replacement `pick`:*
    - *Count:* weight by remaining completions ($"cap" - "drawn"$).
    - *Uniform:* equal weight over non-exhausted choices ($"cap" > "drawn"$).
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      Top-down sampling with a pre-order trie draws pairwise distinct ASTs without rejection#footnote[*Whole:* `branches` are e-nodes $f(c_1, dots, c_k) in c$. *Frontier:* `(e-node, child states)` from the two-state automaton.].
    ]
  ],
)

---

== Frontier Automaton

#grid(
  columns: (1.05fr, 0.95fr),
  column-gutter: 16pt,
  align: (left + horizon, center + horizon),
  [
    #callout(title: "Novel state  →  novel[c]", color: teal, bg: teal-light)[
      - *Discharge:* all children *Shared*, no live `prev` e-node matches (binary search).
      - *Delegate:* assign *Novel* to $>= 1$ child.
    ]
    #v(6pt)
    #callout(
      title: "Shared(pc) state  →  joint[pc] / whole[c]",
      color: accent,
      bg: accent-light,
    )[
      - $c in U$: delegate directly to whole-graph sampling.
      - $c in.not U$: follow live `prev` e-nodes of $p c$ $arrow$ *Shared*($p c_i$).
    ]
  ],
  [
    #diagram(
      spacing: (14mm, 18mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0, 0),
        [*Novel* \ `novel[c]`],
        fill: teal-light,
        stroke: 1.2pt + teal,
        corner-radius: 6pt,
        inset: 7pt,
        name: <nov>,
      ),
      node(
        (0, 1.25),
        [*Shared($p c$)* \ `joint[pc]` / `whole[c]`],
        fill: accent-light,
        stroke: 1.2pt + accent,
        corner-radius: 6pt,
        inset: 7pt,
        name: <sh>,
      ),
      edge(<nov>, "->", loop: 90deg, label: text(size: 11pt)[delegate]),
      edge(
        <nov>,
        <sh>,
        "->",
        bend: -22deg,
        label: text(size: 11pt)[discharge \ (no `prev` node)],
        label-side: left,
      ),
      edge(<sh>, "->", loop: -90deg, label: text(
        size: 11pt,
      )[`prev` nodes of $p c$ \ (or whole if $in U$)]),
    )
  ],
)

---

== Drawing Opt 1 Motivation: Unbranched Chains in the Trie

#grid(
  columns: (1fr, 1fr),
  column-gutter: 16pt,
  align: (center + horizon, center + horizon),
  [
    *Uncompressed Trie*
    #v(4pt)
    #diagram(
      spacing: (9mm, 9mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0, 0),
        [`n₁`],
        fill: rose-light,
        stroke: 1pt + rose,
        corner-radius: 4pt,
        inset: 4pt,
        name: <n1>,
      ),
      node(
        (1, 0),
        [`n₂`],
        fill: rose-light,
        stroke: 1pt + rose,
        corner-radius: 4pt,
        inset: 4pt,
        name: <n2>,
      ),
      node((2, 0), [$dots$], stroke: none, inset: 3pt, name: <d>),
      node(
        (3, 0),
        [`n₄₈₀`],
        fill: rose-light,
        stroke: 1pt + rose,
        corner-radius: 4pt,
        inset: 4pt,
        name: <n480>,
      ),
      edge(<n1>, <n2>, "->"),
      edge(<n2>, <d>, "->"),
      edge(<d>, <n480>, "->"),
    )
    #v(6pt)
    #callout(color: rose, bg: rose-light)[
      \~2.1M nodes (\~150–200 MiB) for unbranched chains.
    ]
  ],
  [
    #pause
    *Goal: Path-Compressed Tail*
    #v(4pt)
    #diagram(
      spacing: (12mm, 9mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0, 0),
        [`n₁`],
        fill: accent-light,
        stroke: 1pt + accent,
        corner-radius: 4pt,
        inset: 5pt,
        name: <c1>,
      ),
      node(
        (1.6, 0),
        [`Tail[k₂, k₃, ..., k₄₈₀]` \ (1 leaf + flat arena slice)],
        fill: teal-light,
        stroke: 1.1pt + teal,
        corner-radius: 5pt,
        inset: 5pt,
        name: <tail>,
      ),
      edge(<c1>, <tail>, "->", stroke: 1.1pt + teal),
    )
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      Store suffixes as flat key slices and split *lazily* on collision.
    ]
  ],
)

---

== Drawing Opt 1: Path-Compressed (Lazy-Tail) Sampling Trie

#grid(
  columns: (1.02fr, 0.98fr),
  column-gutter: 16pt,
  align: (left + horizon, center + horizon),
  [
    - *Unvisited edge:* switch the cursor to *tail-recording mode* and append remaining keys to the arena without creating new trie nodes.
    - *No queries needed:* once off the existing trie, every remaining choice has `drawn = 0`.
    - *Collision:* when a subsequent draw reaches a `Tail`, only its first key is expanded into a trie node.
    #v(6pt)
    #callout(color: teal, bg: teal-light)[
      Samples are identical, with a \~20–25$times$ smaller trie#footnote[Reduces sampling memory by `50–216 MiB` on large benchmarks.].
    ]
  ],
  [
    #pause
    #diagram(
      spacing: (11mm, 14mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0.5, 0),
        [`ROOT` (`drawn=2`)],
        fill: accent-light,
        stroke: 1pt + accent,
        corner-radius: 5pt,
        inset: 5pt,
        name: <root>,
      ),
      node(
        (0.5, 1),
        [`n₁` (`drawn=2`)],
        fill: bg-code,
        stroke: 1pt + slate,
        corner-radius: 5pt,
        inset: 5pt,
        name: <n1>,
      ),
      node(
        (0, 2.1),
        [`Tail[30, 40]` \ (`drawn=1`)],
        fill: teal-light,
        stroke: 1pt + teal,
        corner-radius: 5pt,
        inset: 5pt,
        name: <t1>,
      ),
      node(
        (1.15, 2.1),
        [`Tail[100]` \ (`drawn=1`)],
        fill: amber-light,
        stroke: 1pt + amber,
        corner-radius: 5pt,
        inset: 5pt,
        name: <t2>,
      ),
      edge(<root>, <n1>, "->", label: [`10`]),
      edge(<n1>, <t1>, "->", label: [`20`], label-side: left),
      edge(<n1>, <t2>, "->", label: [`99`], label-side: right),
    )
    #v(2pt)
    #text(
      size: 12pt,
      fill: muted,
    )[Draw 1 `[10,20,30,40]` splits lazily when Draw 2 `[10,99,100]` diverges.]
  ],
)

---

== Drawing Opt 2 Motivation: Branch Lists Pile Up on the Stack

#grid(
  columns: (1fr, 1fr),
  column-gutter: 16pt,
  align: (center + horizon, center + horizon),
  [
    *Eager: \ Cartesian Product Live per Frame*
    #v(4pt)
    #diagram(
      spacing: (10mm, 8.5mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0, 0),
        [Depth 1: `[b₁, b₂, ..., bₘ]` ($O((|"cover"[c]|+1)^k)$)],
        fill: rose-light,
        stroke: 1pt + rose,
        corner-radius: 4pt,
        inset: 7pt,
        name: <f1>,
      ),
      node(
        (0, 1),
        [Depth 2: `[b₁, b₂, ..., bₘ]` (still live)],
        fill: rose-light,
        stroke: 1pt + rose,
        corner-radius: 4pt,
        inset: 5pt,
        name: <f2>,
      ),
      node(
        (0, 2),
        [Depth $L$: `[b₁, b₂, ..., bₘ]`],
        fill: rose-light,
        stroke: 1pt + rose,
        corner-radius: 4pt,
        inset: 5pt,
        name: <fl>,
      ),
      edge(<f1>, <f2>, "->"),
      edge(<f2>, <fl>, "-->"),
    )
  ],
  [
    #pause
    *Goal: \ Stream In Place: Keep Only the Selected Branch*
    #v(4pt)
    #diagram(
      spacing: (10mm, 8.5mm),
      node-stroke: 1pt + navy,
      edge-stroke: 1pt + slate,
      node(
        (0, 0),
        [Depth 1: selected branch `b*` only ($O(1)$)],
        fill: teal-light,
        stroke: 1.1pt + teal,
        corner-radius: 4pt,
        inset: 5pt,
        name: <s1>,
      ),
      node(
        (0, 1),
        [Depth 2: selected branch `b*` only ($O(1)$)],
        fill: teal-light,
        stroke: 1.1pt + teal,
        corner-radius: 4pt,
        inset: 5pt,
        name: <s2>,
      ),
      node(
        (0, 2),
        [Depth $L$: selected branch `b*` only ($O(1)$)],
        fill: teal-light,
        stroke: 1.1pt + teal,
        corner-radius: 4pt,
        inset: 5pt,
        name: <sl>,
      ),
      edge(<s1>, <s2>, "->", stroke: 1.1pt + teal),
      edge(<s2>, <sl>, "-->", stroke: 1.1pt + teal),
    )
  ],
)

---

== Drawing Opt 2: Two-Pass Streaming Branch Selection

#grid(
  columns: (1.05fr, 0.95fr),
  column-gutter: 14pt,
  align: (left + horizon, left + horizon),
  [
    ```python
    def pick_branch(
      candidates: Callable[[], Iterator[Branch]],
      rng: Rng,
    ) -> Branch:
      # Pass 1: total weight (no list allocation)
      total = sum(weight(b) for b in candidates())
      target = rng.randrange(total)
      # Pass 2: stop at selected candidate
      acc = 0
      for b in candidates():
        acc += weight(b)
        if acc > target:
          return b
    ```
  ],
  [
    #pause
    - *In-place iteration:* `candidates()` enumerates child-state combinations without allocating a list#footnote[Pre-resolves non-empty per-slot histograms to prune empty slots early.].
    - *$O(1)$ branch memory:* only the selected branch `b` is kept across recursion.
  ],
)

---

== Summary: Baseline vs. Optimized

#table(
  columns: (auto, 1fr, 1fr),
  inset: 6.5pt,
  stroke: 0.6pt + border,
  fill: (_, y) => if y == 0 { bg-code } else { white },
  table.header([*Component*], [*Baseline*], [*Optimized*]),
  [*Size Scoping*],
  [Eagerly counts every class for $s = 1 dots s^*$],
  [Demand-driven A\* via $"ctx_cost" + "min"$],

  [*`prev` Matching*],
  [Eager global index + match fixpoint],
  [Lazy `prev` nodes + `prev`-class refinement],

  [*Unchanged*],
  [Duplicate `whole`, `joint`, and matches],
  [Unchanged set $U$: `whole` only, early exit],

  [*`joint` Key*], [$(c, p c)$], [$p c$ alone (changed classes only)],

  [*Sampling Trie*],
  [1 trie node per step (uncompressed)],
  [Path-compressed flat key arena + lazy split],

  [*Branch Draw*],
  [Materialized Cartesian product live on stack],
  [Two-pass streaming + in-place iteration],
)
#v(4pt)
#text(size: 13pt, fill: slate)[
  *Measured on math-rewrite benchmarks:* \~50% lower analysis memory, \~20–25$times$ smaller sampling trie, $>= 50$ MiB lower peak RSS, and identical samples.
]
