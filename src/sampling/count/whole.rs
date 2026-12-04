use egg::{Analysis, EGraph, Id, Language};
use num_bigint::BigUint;

use super::LayerTable;
use super::search::{self, IncrementalScan};
use crate::utils::HashMap;

/// Per-class size histograms keyed by canonical e-class id.
pub type ClassHistograms = HashMap<Id, HashMap<usize, BigUint>>;

/// Incremental state for whole-graph size-layered counting.
pub(super) struct WholeScan<'a, L: Language, N: Analysis<L>> {
    egraph: &'a EGraph<L, N>,
    whole: LayerTable<Id, (Id, usize)>,
}

impl<'a, L: Language, N: Analysis<L>> WholeScan<'a, L, N> {
    pub(super) fn new(egraph: &'a EGraph<L, N>) -> Self {
        Self {
            egraph,
            whole: LayerTable::new(),
        }
    }

    pub(super) const fn data(&self) -> &ClassHistograms {
        &self.whole.data
    }

    /// Compute and publish `whole[class][size]`, returning it if non-zero.
    ///
    /// Precondition: every child `(c_i, s_i)` readable at `size` has already
    /// been finalized in `self.whole.data` (guaranteed by decreasing `ctx`
    /// order in [`search::search_min_size`]).
    pub(super) fn step_class_count(
        &mut self,
        class: Id,
        size: usize,
        min_sizes: &HashMap<Id, usize>,
    ) -> Option<BigUint> {
        assert!(self.egraph.clean);
        let mut count = BigUint::ZERO;
        for (node_idx, node) in self.egraph[class].nodes.iter().enumerate() {
            if !search::node_fits(self.egraph, node, size, min_sizes) {
                continue;
            }
            debug_assert!(node.children().iter().all(|&c| self.egraph.find(c) == c));
            if let Some(c) =
                self.whole
                    .node_count((class, node_idx), node.children(), size - 1, |&c| {
                        min_sizes[&c]
                    })
            {
                count += c;
            }
        }
        if count == BigUint::ZERO {
            None
        } else {
            self.whole
                .data
                .entry(class)
                .or_default()
                .insert(size, count.clone());
            Some(count)
        }
    }

    pub(super) fn into_data(self) -> ClassHistograms {
        self.whole.into_data()
    }
}

impl<L: Language, N: Analysis<L>> IncrementalScan for WholeScan<'_, L, N> {
    type Output = ClassHistograms;

    fn step_class(
        &mut self,
        class: Id,
        size: usize,
        min_sizes: &HashMap<Id, usize>,
    ) -> Option<BigUint> {
        self.step_class_count(class, size, min_sizes)
    }

    fn finish(self) -> Self::Output {
        self.into_data()
    }
}

/// Find the smallest root size that makes at least `min_extractable` terms
/// available, returning `(max_size, counts)` exact for `max_size`.
///
/// Steps `L = min_size(root), min_size(root) + 1, ...` incrementally using
/// shortest-path context costs `ctx(c)` and stops at the exact acyclic maximum
/// AST size when no cycle is reachable from `root`.
///
/// # Errors
///
/// Returns `Err(found)` with the total extractable terms found when an
/// acyclic root falls short of `min_extractable`.
pub(crate) fn count<L: Language, N: Analysis<L>>(
    egraph: &EGraph<L, N>,
    root: Id,
    min_extractable: usize,
) -> Result<(usize, ClassHistograms), BigUint> {
    search::search_min_size(egraph, root, min_extractable, WholeScan::new(egraph))
}

#[cfg(test)]
mod tests {
    use egg::SymbolLang;

    use super::*;
    use crate::sampling;

    #[test]
    fn rooted_caps_deep_classes_and_skips_unreachable() {
        // x = {a, f(x)} (cyclic), root = {g(x)}, z unreachable.
        let mut egraph = EGraph::<SymbolLang, ()>::default();
        let a = egraph.add(SymbolLang::leaf("a"));
        let fa = egraph.add(SymbolLang::new("f", vec![a]));
        let root = egraph.add(SymbolLang::new("g", vec![a]));
        let z = egraph.add(SymbolLang::leaf("z"));

        egraph.union(a, fa);
        egraph.rebuild();

        let limit = 6;
        // Root has 1 term at each size 2..=6 (5 total).
        let (used_size, rooted) = count(&egraph, root, 5).unwrap();
        assert_eq!(used_size, limit);

        // x can spend at most limit - 1 through g; one term per size.
        let x_hist = &rooted[&egraph.find(a)];
        let mut x_sizes = x_hist.keys().copied().collect::<Vec<_>>();
        x_sizes.sort_unstable();
        assert_eq!(x_sizes, (1..limit).collect::<Vec<_>>());

        let root_hist = &rooted[&egraph.find(root)];
        let mut root_sizes = root_hist.keys().copied().collect::<Vec<_>>();
        root_sizes.sort_unstable();
        assert_eq!(root_sizes, (2..=limit).collect::<Vec<_>>());

        assert!(!rooted.contains_key(&egraph.find(z)));
    }

    #[test]
    fn sibling_minimums_tighten_budgets() {
        // root = +(x, y) with x = {a, f(x)} (cyclic) and min size 3 for y:
        // x's budget is limit - 1 (the + node) - 3 (the smallest y) = 6.
        let mut egraph = EGraph::<SymbolLang, ()>::default();
        let a = egraph.add(SymbolLang::leaf("a"));
        let fa = egraph.add(SymbolLang::new("f", vec![a]));
        let b = egraph.add(SymbolLang::leaf("b"));
        let fb = egraph.add(SymbolLang::new("f", vec![b]));
        let ffb = egraph.add(SymbolLang::new("f", vec![fb]));
        let root = egraph.add(SymbolLang::new("+", vec![a, ffb]));

        egraph.union(a, fa);
        egraph.rebuild();

        // Root has 1 term at each size 5..=10 (6 total).
        let (used_size, rooted) = count(&egraph, root, 6).unwrap();
        assert_eq!(used_size, 10);

        let mut x_sizes = rooted[&egraph.find(a)].keys().copied().collect::<Vec<_>>();
        x_sizes.sort_unstable();
        assert_eq!(x_sizes, (1..=6).collect::<Vec<_>>());

        let mut root_sizes = rooted[&egraph.find(root)]
            .keys()
            .copied()
            .collect::<Vec<_>>();
        root_sizes.sort_unstable();
        assert_eq!(root_sizes, (5..=10).collect::<Vec<_>>());
    }

    #[test]
    fn suffix_tables_match_tightened_suffix_convolutions() {
        // Custom wrapper scan that stops at `stop_limit` and returns the raw
        // `LayerTable` so we can inspect its tightened suffix entries.
        struct CaptureScan<'a, L: Language, N: Analysis<L>> {
            inner: WholeScan<'a, L, N>,
            stop_limit: usize,
            root: Id,
        }
        impl<L: Language, N: Analysis<L>> IncrementalScan for CaptureScan<'_, L, N> {
            type Output = LayerTable<Id, (Id, usize)>;

            fn step_class(
                &mut self,
                class: Id,
                size: usize,
                min_sizes: &HashMap<Id, usize>,
            ) -> Option<BigUint> {
                self.inner.step_class_count(class, size, min_sizes);
                (class == self.root && size == self.stop_limit).then_some(BigUint::ONE)
            }

            fn finish(self) -> Self::Output {
                self.inner.whole
            }
        }

        let mut egraph = EGraph::<SymbolLang, ()>::default();
        let a = egraph.add(SymbolLang::leaf("a"));
        let b = egraph.add(SymbolLang::leaf("b"));
        let apb = egraph.add(SymbolLang::new("+", vec![a, b]));
        let gab = egraph.add(SymbolLang::new("g", vec![apb, b]));
        let big = egraph.add(SymbolLang::new("g", vec![gab, gab]));
        let oversized = egraph.add(SymbolLang::new("h", vec![big, gab, gab]));
        // Only fitting nodes of arity >= 3 store suffix tables.
        let root = egraph.add(SymbolLang::new("h", vec![gab, apb, b]));
        egraph.union(root, oversized);

        egraph.union(a, apb);
        egraph.rebuild();

        let limit = 9;
        let root = egraph.find(root);
        let min_sizes = search::min_sizes(&egraph);
        let (used, whole) = search::search_min_size(
            &egraph,
            root,
            1,
            CaptureScan {
                inner: WholeScan::new(&egraph),
                stop_limit: limit,
                root,
            },
        )
        .unwrap();
        assert_eq!(used, limit);

        // Verify the fitting ternary node `h(gab, apb, b)` has a tightened suffix
        // table and `h(big, gab, gab)` (min size 1 + 7 + 3 + 3 = 14 > 9) has none.
        for (node_idx, node) in egraph[root].nodes.iter().enumerate() {
            let children = node.children();
            let fits = search::node_fits(&egraph, node, limit, &min_sizes);
            let Some(tables) = whole.suffix.get(&(root, node_idx)) else {
                assert!(
                    children.len() <= 2 || !fits,
                    "fitting nodes of arity >= 3 populate suffix tables"
                );
                continue;
            };
            assert!(
                children.len() >= 3 && fits,
                "arity <= 2 or oversized nodes allocate no suffix tables"
            );
            let histograms = children
                .iter()
                .map(|c| whole.data.get(c).cloned().unwrap_or_default())
                .collect::<Vec<_>>();
            let total_budget = limit - 1;
            let mut prefix_min = 0;
            assert_eq!(tables.len(), children.len() - 2);
            for (j, table) in tables.iter().enumerate() {
                prefix_min += min_sizes[&egraph.find(children[j])];
                let tight_budget = total_budget - prefix_min;
                let expected = sampling::suffix_convolutions(&histograms, tight_budget);
                assert_eq!(table, &expected[j + 1]);
            }
        }
    }
}
