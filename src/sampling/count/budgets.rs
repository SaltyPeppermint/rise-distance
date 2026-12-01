use egg::{Analysis, AstSize, EGraph, Id, Language};
use num_bigint::BigUint;

use crate::analysis::semilattice::SemiLatticeAnalysis;
use crate::utils::{HashMap, UniqueQueue};

/// Precomputed minimum extraction sizes for every canonical e-class.
#[derive(Debug, Clone)]
pub(super) struct MinSizes {
    min_sizes: HashMap<Id, usize>,
}

impl MinSizes {
    /// Run a single bottom-up `AstSize` analysis over `egraph`.
    pub(super) fn new<L: Language, N: Analysis<L>>(egraph: &EGraph<L, N>) -> Self {
        assert!(egraph.clean);
        let mut min_sizes = HashMap::default();
        AstSize.one_shot_analysis(egraph, &mut min_sizes);
        Self { min_sizes }
    }

    #[must_use]
    pub(super) fn get(&self, id: Id) -> usize {
        self.min_sizes[&id]
    }

    /// Compute canonical class budgets for `root` and `limit`, reusing these minima.
    pub(super) fn budgets_for<L: Language, N: Analysis<L>>(
        &self,
        egraph: &EGraph<L, N>,
        root: Id,
        limit: usize,
    ) -> RootBudgets<'_> {
        assert!(egraph.clean);
        let root = egraph.find(root);
        let budgets = class_budgets(egraph, root, limit, &self.min_sizes);
        RootBudgets {
            budgets,
            min_sizes: self,
            root,
            limit,
        }
    }
}

/// Yield geometrically growing caps starting at `root_min`, clamped to
/// `max_cap` when finite (`Some(upper)`).
///
/// Yields nothing when `max_cap` is `Some(upper)` with `root_min > upper`.
pub(super) fn doubling_caps(
    root_min: usize,
    max_cap: Option<usize>,
    initial_step: usize,
) -> impl Iterator<Item = usize> {
    let step = initial_step.max(1);
    let upper = max_cap.unwrap_or(usize::MAX);
    std::iter::successors(
        (root_min <= upper).then_some((root_min, step)),
        move |&(cap, headroom)| {
            (cap < upper).then(|| {
                (
                    root_min.saturating_add(headroom).min(upper),
                    headroom.saturating_mul(2),
                )
            })
        },
    )
    .map(|(cap, _)| cap)
}

/// Reachability summary of a canonical root in an e-graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ReachableSummary {
    /// Exact maximum extractable AST size from `root`, or `None` if a cycle
    /// is reachable from `root`.
    pub(super) max_size: Option<usize>,
    /// Number of canonical classes reachable from `root`.
    pub(super) classes: usize,
    /// Total e-nodes across canonical classes reachable from `root`.
    pub(super) nodes: usize,
}

/// Inspect the subgraph reachable from `root` in one iterative DFS.
///
/// Each entry in `max_sizes` starts as `None` (visiting) and becomes
/// `Some(max)` on exit iff every reachable descendant is acyclic; cycles and
/// any class that can reach one stay `None`.
pub(super) fn reachable_summary<L: Language, N: Analysis<L>>(
    egraph: &EGraph<L, N>,
    root: Id,
) -> ReachableSummary {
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

    ReachableSummary {
        max_size: max_sizes[&root],
        classes: max_sizes.len(),
        nodes: max_sizes.keys().map(|&c| egraph[c].nodes.len()).sum(),
    }
}

/// Per-class size bounds and minima for extractions from one root.
#[derive(Debug, Clone)]
pub(super) struct RootBudgets<'a> {
    budgets: HashMap<Id, usize>,
    min_sizes: &'a MinSizes,
    root: Id,
    limit: usize,
}

impl RootBudgets<'_> {
    #[must_use]
    pub(super) fn budget(&self, id: Id) -> Option<usize> {
        self.budgets.get(&id).copied()
    }

    #[must_use]
    fn min_size(&self, id: Id) -> usize {
        self.min_sizes.get(id)
    }

    #[must_use]
    pub(super) const fn budgets(&self) -> &HashMap<Id, usize> {
        &self.budgets
    }

    #[must_use]
    pub(super) const fn root(&self) -> Id {
        self.root
    }

    #[must_use]
    pub(super) const fn limit(&self) -> usize {
        self.limit
    }

    /// Whether `node` fits its class budget at minimum child sizes.
    #[must_use]
    pub(super) fn node_fits<L: Language, N: Analysis<L>>(
        &self,
        egraph: &EGraph<L, N>,
        class: Id,
        node: &L,
    ) -> bool {
        let Some(budget) = self.budget(class) else {
            return false;
        };
        node.children()
            .iter()
            .try_fold(1usize, |size, &child| {
                size.checked_add(self.min_size(egraph.find(child)))
            })
            .is_some_and(|minimum| minimum <= budget)
    }

    /// Drop entries outside these budgets from a histogram table keyed by `K`.
    pub(super) fn prune_histograms<K, F>(
        &self,
        data: &mut HashMap<K, HashMap<usize, BigUint>>,
        curr_of: F,
    ) where
        K: Copy,
        F: Fn(K) -> Id,
    {
        data.retain(|&key, hist| {
            let Some(limit) = self.budget(curr_of(key)) else {
                return false;
            };
            hist.retain(|&size, _| size <= limit);
            !hist.is_empty()
        });
    }
}

/// Largest subterm size usable by each class below `limit` from `root`.
/// Unreachable classes are ignored and not included in the result.
fn class_budgets<L: Language, N: Analysis<L>>(
    egraph: &EGraph<L, N>,
    root: Id,
    limit: usize,
    min_sizes: &HashMap<Id, usize>,
) -> HashMap<Id, usize> {
    let mut budgets = [(egraph.find(root), limit)]
        .into_iter()
        .collect::<HashMap<_, _>>();
    let mut pending = budgets.keys().copied().collect::<UniqueQueue<_>>();

    while let Some(id) = pending.pop() {
        let Some(children_total) = budgets[&id].checked_sub(1) else {
            continue;
        };
        for node in &egraph[id].nodes {
            let children = node.children();
            let mins_sum: usize = children
                .iter()
                .map(|&child| min_sizes[&egraph.find(child)])
                .sum();
            if mins_sum > children_total {
                // The node cannot fit within this class's budget at all.
                continue;
            }
            for &child in children {
                let child = egraph.find(child);
                // The child gets whatever remains when its siblings are as
                // small as possible.
                let child_budget = children_total - (mins_sum - min_sizes[&child]);
                if budgets.get(&child).is_none_or(|&b| b < child_budget) {
                    budgets.insert(child, child_budget);
                    pending.insert(child);
                }
            }
        }
    }
    budgets
}

#[cfg(test)]
mod tests {
    use egg::{EGraph, SymbolLang};

    use super::{ReachableSummary, doubling_caps, reachable_summary};

    #[test]
    fn doubling_caps_grows_geometrically_and_clamps_to_cap() {
        assert_eq!(
            doubling_caps(1, Some(20), 2).collect::<Vec<_>>(),
            vec![1, 3, 5, 9, 17, 20]
        );
        assert_eq!(doubling_caps(5, Some(5), 2).collect::<Vec<_>>(), vec![5]);
        assert!(doubling_caps(6, Some(5), 2).next().is_none());
        assert_eq!(
            doubling_caps(1, Some(10), 0).collect::<Vec<_>>(),
            vec![1, 2, 3, 5, 9, 10]
        );
        assert_eq!(
            doubling_caps(10, None, 2).take(5).collect::<Vec<_>>(),
            vec![10, 12, 14, 18, 26]
        );
    }

    #[test]
    fn reachable_summary_handles_dag_self_loop_and_deeper_cycle() {
        // Acyclic DAG: root = f(g(a), g(a)) where g(a) == b -> max at g(a) is 2, root is 5.
        let mut dag = EGraph::<SymbolLang, ()>::default();
        let a = dag.add(SymbolLang::leaf("a"));
        let b = dag.add(SymbolLang::leaf("b"));
        let ga = dag.add(SymbolLang::new("g", vec![a]));
        dag.union(ga, b);
        let root = dag.add(SymbolLang::new("f", vec![ga, ga]));
        let _unreachable = dag.add(SymbolLang::leaf("z"));
        dag.rebuild();
        assert_eq!(
            reachable_summary(&dag, root),
            ReachableSummary {
                max_size: Some(5),
                classes: 3,
                nodes: 4,
            }
        );

        // Self-loop on child reachable from root.
        let mut cyc = EGraph::<SymbolLang, ()>::default();
        let x0 = cyc.add(SymbolLang::leaf("x0"));
        let hx = cyc.add(SymbolLang::new("h", vec![x0]));
        cyc.union(x0, hx);
        let y = cyc.add(SymbolLang::leaf("y"));
        let pair = cyc.add(SymbolLang::new("p", vec![x0, y]));
        cyc.rebuild();
        assert_eq!(
            reachable_summary(&cyc, pair),
            ReachableSummary {
                max_size: None,
                classes: 3,
                nodes: 4,
            }
        );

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
            assert_eq!(
                reachable_summary(&two_cycle, r),
                ReachableSummary {
                    max_size: None,
                    classes: 4,
                    nodes: 6,
                }
            );
        }
    }
}
