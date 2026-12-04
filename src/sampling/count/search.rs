use std::cmp::Reverse;
use std::collections::BinaryHeap;

use egg::{Analysis, AstSize, EGraph, Id, Language};
use num_bigint::BigUint;

use crate::analysis::semilattice::SemiLatticeAnalysis;
use crate::utils::{HashMap, HashSet};

/// Run a single bottom-up `AstSize` analysis over `egraph` to compute the
/// minimum extraction size for every canonical e-class.
pub(super) fn min_sizes<L: Language, N: Analysis<L>>(egraph: &EGraph<L, N>) -> HashMap<Id, usize> {
    assert!(egraph.clean);
    let mut min_sizes = HashMap::default();
    AstSize.one_shot_analysis(egraph, &mut min_sizes);
    min_sizes
}

/// Whether `node` can produce any term of size `<= size` given `min_sizes`.
#[must_use]
pub(super) fn node_fits<L: Language, N: Analysis<L>>(
    egraph: &EGraph<L, N>,
    node: &L,
    size: usize,
    min_sizes: &HashMap<Id, usize>,
) -> bool {
    node.children()
        .iter()
        .try_fold(1usize, |acc, &child| {
            acc.checked_add(min_sizes[&egraph.find(child)])
        })
        .is_some_and(|minimum| minimum <= size)
}

/// Incremental per-class scan state driven by [`search_min_size`].
pub(super) trait IncrementalScan {
    type Output;

    /// Compute counts for active canonical `class` at exact size `size`.
    /// Returns the target count at `(class, size)` if non-zero (only consumed
    /// when `class == root`).
    fn step_class(
        &mut self,
        class: Id,
        size: usize,
        min_sizes: &HashMap<Id, usize>,
    ) -> Option<BigUint>;

    /// Consume this scan and assemble the final output after all search
    /// metadata (`min_sizes`, A* heap, active buckets) has been dropped.
    fn finish(self) -> Self::Output;
}

/// Find the smallest root size `L` that makes at least `min_extractable` target
/// terms available, stepping `L = min(root), min(root) + 1, ...` incrementally.
///
/// Uses an A* priority queue ordered by activation threshold
/// `L_0(c) = ctx(c) + min(c)` (where `ctx(c)` is the shortest-path context cost
/// from `root` and `min(c)` is a consistent heuristic). Classes activate lazily
/// at `L = L_0(c)` and are stepped in decreasing `ctx(c)` order (increasing
/// `s_c = L - ctx(c)`), which is strictly acyclic even on cyclic e-graphs.
///
/// Stops at the exact acyclic maximum AST size when no cycle is reachable from
/// `root`, returning `Err(found)`.
pub(super) fn search_min_size<L, N, S>(
    egraph: &EGraph<L, N>,
    root: Id,
    min_extractable: usize,
    mut scan: S,
) -> Result<(usize, S::Output), BigUint>
where
    L: Language,
    N: Analysis<L>,
    S: IncrementalScan,
{
    assert!(egraph.clean);
    let root = egraph.find(root);
    let mins = min_sizes(egraph);
    let root_min = mins[&root];
    let upper = reachable_max_size(egraph, root).unwrap_or(usize::MAX);
    let threshold = BigUint::from(min_extractable);

    // Min-heap ordered by `(l0, ctx, id)` where `l0 = ctx + min(id)`.
    let mut heap = BinaryHeap::new();
    let mut best_ctx = HashMap::default();
    let mut finalized = HashSet::default();
    let mut active_by_ctx = Vec::new();

    if root_min <= upper {
        best_ctx.insert(root, 0);
        heap.push(Reverse((root_min, 0, root)));
    }

    let mut term_count = BigUint::ZERO;
    for limit in root_min..=upper {
        while let Some(&Reverse((l0, ctx, class))) = heap.peek() {
            if l0 > limit {
                break;
            }
            heap.pop();
            if !finalized.insert(class) {
                continue;
            }
            debug_assert_eq!(best_ctx[&class], ctx);

            if active_by_ctx.len() <= ctx {
                active_by_ctx.resize_with(ctx + 1, Vec::new);
            }
            active_by_ctx[ctx].push(class);

            for node in &egraph[class].nodes {
                let children = node.children();
                if children.is_empty() {
                    continue;
                }
                let Some(mins_sum) = children
                    .iter()
                    .try_fold(0usize, |acc, &ch| acc.checked_add(mins[&egraph.find(ch)]))
                else {
                    continue;
                };
                for &raw_child in children {
                    let child = egraph.find(raw_child);
                    if finalized.contains(&child) {
                        continue;
                    }
                    let child_min = mins[&child];
                    let edge_weight = 1 + (mins_sum - child_min);
                    let Some(cand_ctx) = ctx.checked_add(edge_weight) else {
                        continue;
                    };
                    let Some(cand_l0) = cand_ctx.checked_add(child_min) else {
                        continue;
                    };
                    if cand_l0 > upper {
                        continue;
                    }
                    if best_ctx.get(&child).is_none_or(|&prev| cand_ctx < prev) {
                        best_ctx.insert(child, cand_ctx);
                        heap.push(Reverse((cand_l0, cand_ctx, child)));
                    }
                }
            }
        }

        debug_assert_eq!(active_by_ctx[0], [root]);
        for (ctx, classes) in active_by_ctx.iter().enumerate().skip(1).rev() {
            let size = limit - ctx;
            for &class in classes {
                scan.step_class(class, size, &mins);
            }
        }
        let root_count = scan.step_class(root, limit, &mins);

        if let Some(count) = root_count {
            term_count += count;
            if term_count >= threshold {
                eprintln!(
                    "DEBUG: SEARCH root_min={root_min} limit={limit} active={}/{} discovered ({} total), dijkstra_avoided={}",
                    finalized.len(),
                    best_ctx.len(),
                    egraph.number_of_classes(),
                    best_ctx
                        .iter()
                        .filter(|&(c, &ctx)| !finalized.contains(c) && ctx < limit)
                        .count(),
                );
                drop(heap);
                drop(best_ctx);
                drop(finalized);
                drop(active_by_ctx);
                drop(mins);
                return Ok((limit, scan.finish()));
            }
        }
    }

    Err(term_count)
}

/// Return the exact maximum extractable AST size from `root`, or `None` if a
/// cycle is reachable from `root`, in one iterative DFS.
///
/// Each entry in `max_sizes` starts as `None` (visiting) and becomes
/// `Some(max)` on exit iff every reachable descendant is acyclic; cycles and
/// any class that can reach one stay `None`.
fn reachable_max_size<L: Language, N: Analysis<L>>(
    egraph: &EGraph<L, N>,
    root: Id,
) -> Option<usize> {
    enum Frame {
        Enter(Id),
        Exit(Id),
    }

    assert!(egraph.clean);
    let root = egraph.find(root);
    let mut max_sizes = HashMap::default();
    let mut stack = vec![Frame::Enter(root)];

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(c) => {
                if max_sizes.try_insert(c, None).is_ok() {
                    stack.push(Frame::Exit(c));
                    stack.extend(
                        egraph[c]
                            .nodes
                            .iter()
                            .flat_map(Language::children)
                            .map(|&child| Frame::Enter(egraph.find(child))),
                    );
                }
            }
            Frame::Exit(c) => {
                let class_max = egraph[c].nodes.iter().try_fold(0usize, |best, node| {
                    let node_max = node.children().iter().try_fold(1usize, |acc, &child| {
                        Some(acc.saturating_add(max_sizes[&egraph.find(child)]?))
                    })?;
                    Some(best.max(node_max))
                });
                max_sizes.insert(c, class_max);
            }
        }
    }

    max_sizes[&root]
}

#[cfg(test)]
mod tests {
    use egg::{EGraph, SymbolLang};

    use super::reachable_max_size;

    #[test]
    fn reachable_max_size_handles_dag_self_loop_and_deeper_cycle() {
        // Acyclic DAG: root = f(g(a), g(a)) where g(a) == b -> max at g(a) is 2, root is 5.
        let mut dag = EGraph::<SymbolLang, ()>::default();
        let a = dag.add(SymbolLang::leaf("a"));
        let b = dag.add(SymbolLang::leaf("b"));
        let ga = dag.add(SymbolLang::new("g", vec![a]));
        dag.union(ga, b);
        let root = dag.add(SymbolLang::new("f", vec![ga, ga]));
        let _unreachable = dag.add(SymbolLang::leaf("z"));
        dag.rebuild();
        assert_eq!(reachable_max_size(&dag, root), Some(5));

        // Self-loop on child reachable from root.
        let mut cyc = EGraph::<SymbolLang, ()>::default();
        let x0 = cyc.add(SymbolLang::leaf("x0"));
        let hx = cyc.add(SymbolLang::new("h", vec![x0]));
        cyc.union(x0, hx);
        let y = cyc.add(SymbolLang::leaf("y"));
        let pair = cyc.add(SymbolLang::new("p", vec![x0, y]));
        cyc.rebuild();
        assert_eq!(reachable_max_size(&cyc, pair), None);

        // Multi-class cycle (a -> b -> a) reachable after an acyclic sibling finishes.
        let mut two_cycle = EGraph::<SymbolLang, ()>::default();
        let leaf = two_cycle.add(SymbolLang::leaf("leaf"));
        let a0 = two_cycle.add(SymbolLang::leaf("a0"));
        let b0 = two_cycle.add(SymbolLang::leaf("b0"));
        let f_b = two_cycle.add(SymbolLang::new("f", vec![b0]));
        let g_a = two_cycle.add(SymbolLang::new("g", vec![a0]));
        two_cycle.union(a0, f_b);
        two_cycle.union(b0, g_a);
        let r_acyclic_then_cyc = two_cycle.add(SymbolLang::new("r1", vec![a0, leaf]));
        let r_cyc_then_acyclic = two_cycle.add(SymbolLang::new("r2", vec![leaf, a0]));
        two_cycle.rebuild();
        for r in [r_acyclic_then_cyc, r_cyc_then_acyclic] {
            assert_eq!(reachable_max_size(&two_cycle, r), None);
        }
    }
}
