# Documentation

This codebase generates random seed expressions, runs equality saturation
(e-graphs), and samples exact-size terms from the resulting e-graphs — either
from the **whole** e-graph or strictly from the **novel frontier** (terms
newly derivable in `curr` that did not exist in an earlier snapshot `prev`).

All sampling is **exact by construction**: rather than guessing terms and
rejecting invalid, oversized, duplicate, or already-seen ones, every algorithm
first **counts** valid terms by exact AST size and then **draws** directly from
the valid set in a single top-down pass.

```text
  Grammar ──► Seed terms                    (1. random_terms.md)
                 │
                 ▼  equality saturation
           E-graph (curr, optional prev)
                 │
        ┌────────┴────────────────┐
        ▼                         ▼
   Whole e-graph            Novel frontier (curr \ prev)
   2. egraph_counting.md    4. frontier_counting.md
   3. egraph_drawing.md     5. frontier_drawing.md
```

## Reading order

Each document builds on the ones before it:

1. **[Random term generation](random_terms.md)** — Sampling seed terms of exact
   AST size uniformly from a grammar before any e-graph exists, including
   well-scoped binder operators (`Diff`, `Integral`).
2. **[Counting terms in an e-graph](egraph_counting.md)** — How size-layered
   dynamic programming (`LayerTable`) handles cyclic e-graphs, how root budgets
   (`RootBudgets`) skip irrelevant subgraphs, and how geometric cap doubling
   (`search_min_size`) finds the smallest size with enough terms.
3. **[Drawing terms from an e-graph](egraph_drawing.md)** — How top-down
   construction (`GraphDrawer`, `draw_children`), pluggable selection policies
   (`Weigher`: `Count`, `Uniform`, `Smallest`), and `SampledTrie` draw distinct
   terms without replacement and with zero rejection retries.
4. **[Counting novel frontier terms](frontier_counting.md)** — Extending
   e-graph counting to separate terms shared with `prev` (`joint`) from genuinely
   new terms (`novel`) via match enumeration and simultaneous whole/joint
   scanning.
5. **[Drawing novel frontier terms](frontier_drawing.md)** — Extending top-down
   drawing with a two-state tree automaton (`Novel` / `SharedWith`) so every
   drawn term is guaranteed absent from `prev`, with a full worked example and
   correctness proof.

## Quick map to the code

| Stage | Key types | Source |
| :--- | :--- | :--- |
| Grammar seed sampling | `Grammar`, `Samplable`, `SizeUniformSampler` | [`src/generator.rs`](../src/generator.rs) |
| Root budgets & cap search | `RootBudgets`, `ReachableSummary`, `SizeScan`, `search_min_size` | [`src/sampling/count/budgets.rs`](../src/sampling/count/budgets.rs) |
| Size-layered DP kernel | `LayerTable` | [`src/sampling/count/mod.rs`](../src/sampling/count/mod.rs) |
| Whole-graph counting | `whole::count`, `WholeScan` | [`src/sampling/count/whole.rs`](../src/sampling/count/whole.rs) |
| Novel frontier counting | `NovelTermCount`, `NovelScan`, `NodeMatch`, `enumerate_matches` | [`src/sampling/count/novel.rs`](../src/sampling/count/novel.rs) |
| Previous-boundary lookup | `PrevId`, `PrevIndex`, `PreviousLookup` | [`src/previous.rs`](../src/previous.rs) |
| Shared drawing & policies | `Package`, `GraphDrawer`, `CountTable`, `Drawer`, `SamplePackage`, `draw_children`, `Weigher`, `SampledTrie` | [`src/sampling/draw/mod.rs`](../src/sampling/draw/mod.rs), [`src/sampling/weigher.rs`](../src/sampling/weigher.rs), [`src/sampling/draw/trie.rs`](../src/sampling/draw/trie.rs) |
| Whole-graph drawing | `WholePackage`, `WholeContext` | [`src/sampling/draw/whole.rs`](../src/sampling/draw/whole.rs) |
| Novel frontier drawing | `FrontierPackage`, `FrontierContext`, `State` | [`src/sampling/draw/frontier.rs`](../src/sampling/draw/frontier.rs) |
