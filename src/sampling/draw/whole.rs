use egg::{Analysis, EGraph, Id, Language};
use num_bigint::BigUint;
use smallvec::SmallVec;

use super::weigher::{Choice, Weigher};
use super::{CountTable, DrawCursor, Package, draw_node};
use crate::eqsat::EqsatResult;
use crate::origin::GuideBuilder;
use crate::sampling::count::whole::{self, ClassHistograms};
use crate::sampling::{self, INLINE_ARITY};
use crate::utils::HashMap;

pub(super) struct WholeContext<'a, 'b, L: Language, N: Analysis<L>> {
    counts: &'a ClassHistograms,
    graph: &'b EGraph<L, N>,
    weigher: Weigher,
}

impl<'a, 'b, L: Language, N: Analysis<L>> WholeContext<'a, 'b, L, N> {
    pub(super) const fn new(
        counts: &'a ClassHistograms,
        graph: &'b EGraph<L, N>,
        weigher: Weigher,
    ) -> Self {
        Self {
            counts,
            graph,
            weigher,
        }
    }

    /// The counted histograms of a node's children, or `None` if any child was
    /// not counted (count = 0).
    fn child_hists(&self, node: &L) -> Option<SmallVec<[&HashMap<usize, BigUint>; INLINE_ARITY]>> {
        node.children()
            .iter()
            .map(|&c| self.counts.get(&self.graph.find(c)))
            .collect()
    }

    pub(super) fn construct(
        &self,
        id: Id,
        size: usize,
        rest_total: Option<&BigUint>,
        cursor: &mut DrawCursor<'_>,
        out: &mut GuideBuilder<L>,
    ) -> Id {
        let canon_id = self.graph.find(id);
        let eclass = &self.graph[canon_id];
        let child_budget = size - 1;
        let active_rest = cursor.active_rest(rest_total);

        let feasible_nodes = eclass
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(node_idx, node)| {
                let hists = self.child_hists(node)?;
                let count = sampling::convolve_at(&hists, child_budget)?;
                Some((node_idx, count, hists))
            })
            .collect::<Vec<_>>();
        let choices = feasible_nodes
            .iter()
            .map(|(node_idx, count, _)| Choice::branch(*node_idx, count))
            .collect::<Vec<_>>();
        let (pick_idx, _, hists) =
            &feasible_nodes[self.weigher.pick(&choices, active_rest, cursor)];

        cursor.step(*pick_idx);
        draw_node(
            &eclass.nodes[*pick_idx],
            canon_id,
            self.weigher,
            hists,
            child_budget,
            active_rest,
            cursor,
            out,
            |_, child_id, child_size, child_rest, cur, out| {
                self.construct(child_id, child_size, child_rest, cur, out)
            },
        )
    }
}

impl<L: Language, N: Analysis<L>> CountTable<L, N> for ClassHistograms {
    fn root_histogram(&self, root: Id) -> Option<&HashMap<usize, BigUint>> {
        self.get(&root)
    }

    fn draw_root(
        &self,
        graph: &EGraph<L, N>,
        root: Id,
        size: usize,
        weigher: Weigher,
        cursor: &mut DrawCursor<'_>,
        out: &mut GuideBuilder<L>,
    ) {
        WholeContext {
            counts: self,
            graph,
            weigher,
        }
        .construct(root, size, Some(&BigUint::ONE), cursor, out);
    }
}

/// Borrowed e-graph and complete count tables for whole-graph sample
/// construction.
pub type WholePackage<'a, L, N> = Package<'a, L, N, ClassHistograms>;

impl<'a, L: Language, N: Analysis<L>> WholePackage<'a, L, N> {
    /// Build a package ending at the smallest root size that makes at least
    /// `min_extractable` terms available.
    ///
    /// Steps `L = min_size(root), min_size(root) + 1, ...` incrementally using
    /// shortest-path context costs and stops at the exact acyclic max size (if
    /// finite). Unlike the frontier package there is no previous boundary to
    /// subtract, so every term the root can extract counts toward the threshold.
    ///
    /// # Errors
    ///
    /// Returns `Err(found)` with the total extractable terms found if the
    /// graph has fewer than `min_extractable` terms or package assembly fails.
    pub fn build(
        result: &'a EqsatResult<L, N>,
        min_extractable: usize,
    ) -> Result<(usize, Self), BigUint> {
        Self::build_with(result.curr(), result.root(), |eg, r| {
            whole::count(eg, r, min_extractable)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DrawingError, GraphDrawer, SamplePackage, test_helpers};
    use super::*;
    use crate::langs::math::{self, Math};
    use Weigher::{Count, Uniform};

    type WholeDrawer<'a, 'b, L, N> = GraphDrawer<'a, 'b, L, N, ClassHistograms>;

    fn rooted_counts(
        min_extractable: usize,
        graph: &EGraph<Math, ()>,
        root: Id,
    ) -> HashMap<Id, HashMap<usize, BigUint>> {
        whole::count(graph, root, min_extractable)
            .expect("test graph has enough terms")
            .1
    }

    #[test]
    fn build_stops_at_min_extractable() {
        // Unioning `a` with the root of (+ a b) creates a cycle: the root
        // class extracts a, (+ a b), (+ (+ a b) b), ... — one term each at
        // sizes 1, 3, 5, ... The whole package ignores prev entirely, so a
        // threshold of 3 terms must yield max_size = 5 (where the frontier
        // would yield 9).
        let result = test_helpers::cyclic_add_eqsat_result();
        let (used_max_size, package) =
            WholePackage::build(&result, 3).expect("build should succeed");

        assert_eq!(used_max_size, 5);
        let mut keys = package.root_histogram().keys().copied().collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(keys, vec![1, 3, 5]);
    }

    #[test]
    fn build_reports_insufficient_terms_when_short() {
        // A single leaf has exactly one extractable term, so a threshold of
        // 3 can never be met and the acyclic bound stops the scan cleanly.
        let result = test_helpers::eqsat_result_from_boundary(
            |g| (g.add(math::sym("a")), ()),
            |_, _, ()| {},
        );
        let Err(found) = WholePackage::build(&result, 3) else {
            panic!("a single term cannot satisfy a threshold of 3");
        };

        assert_eq!(found, BigUint::from(1u32));
    }

    #[test]
    fn draw_batch_errors_when_size_undersupplied() {
        // Root Add([a-class, b-class]) has 2 * 3 = 6 distinct terms of size 3.
        // A batch is all-or-nothing: exactly 6 is satisfiable, and asking for
        // more than the size holds fails instead of returning a short draw.
        let mut graph = EGraph::<Math, ()>::new(());
        let a1 = graph.add(math::sym("a1"));
        let a2 = graph.add(math::sym("a2"));
        graph.union(a1, a2);
        let b1 = graph.add(math::sym("b1"));
        let b2 = graph.add(math::sym("b2"));
        let b3 = graph.add(math::sym("b3"));
        graph.union(b1, b2);
        graph.union(b1, b3);
        let root = graph.add(Math::Add([a1, b1]));
        graph.rebuild();

        let counts = rooted_counts(6, &graph, root);
        let drawer = WholeDrawer::new(&counts, &graph, root, Count);

        let exact = drawer
            .draw_batch(&[(3, 6)], [1, 2])
            .expect("the size holds exactly the requested 6 terms");
        assert_eq!(exact.len(), 6, "should return exactly the 6 distinct terms");

        assert!(
            matches!(
                drawer.draw_batch(&[(3, 1000)], [1, 2]),
                Err(DrawingError::InsufficientTerms)
            ),
            "a size that cannot supply the request fails the batch"
        );
    }

    #[test]
    fn draw_batch_errors_when_any_size_is_short() {
        // Root Ln(a) has exactly one term of size 2 and nothing at size 5.
        // The satisfiable size alone succeeds, but pairing it with an empty
        // size fails the whole batch rather than silently dropping it.
        let mut graph = EGraph::<Math, ()>::new(());
        let a = graph.add(math::sym("a"));
        let root = graph.add(Math::Ln(a));
        graph.rebuild();

        let counts = rooted_counts(1, &graph, root);
        let drawer = WholeDrawer::new(&counts, &graph, root, Uniform);

        let satisfiable = drawer
            .draw_batch(&[(2, 1)], [1, 2])
            .expect("the lone size-2 term satisfies a request for one");
        assert_eq!(satisfiable.len(), 1);

        assert!(
            matches!(
                drawer.draw_batch(&[(2, 1), (5, 5)], [1, 2]),
                Err(DrawingError::InsufficientTerms)
            ),
            "an empty size poisons an otherwise satisfiable batch"
        );

        assert!(
            matches!(
                drawer.draw_batch(&[(5, 5)], [1, 2]),
                Err(DrawingError::InsufficientTerms)
            ),
            "a wholly empty request returns an Error"
        );
    }

    #[test]
    fn skewed_uniform_draw_succeeds_without_rejection() {
        // Build a chain of 12 unary splits where each level has one 1-term
        // branch (`sin(leaf)`) and one continuation (`cos(next)`), ending in a
        // class with 16 leaves. Under local `Uniform`, any single term in the
        // deep 16-leaf branch has probability 2^-12 * 1/16 = 2^-16, so 32x
        // rejection sampling would fail to draw all 28 size-13 terms (or even
        // just 10 of them). Exact trie exclusion must return every term.
        let mut graph = EGraph::<Math, ()>::new(());
        let mut leaves = Vec::new();
        for i in 0..16 {
            leaves.push(graph.add(math::sym(&format!("x{i}"))));
        }
        let base = leaves[0];
        for &leaf in &leaves[1..] {
            graph.union(base, leaf);
        }

        // Pad `base` down a 12-level spine where each level also has a
        // single-term branch of matching size.
        let mut cur = base;
        let mut single_chain = graph.add(math::sym("s"));
        for _ in 0..12 {
            let wide = graph.add(Math::Cos(cur));
            let narrow = graph.add(Math::Sin(single_chain));
            graph.union(wide, narrow);
            cur = wide;
            single_chain = graph.add(Math::Ln(single_chain));
        }
        graph.rebuild();

        let target_size = 13;
        let counts = rooted_counts(28, &graph, cur);
        let root = graph.find(cur);
        // 16 terms through the deep `cos^12` spine + 12 narrow `cos^k(sin(ln^...))`
        // branches = 28 total terms of size 13.
        assert_eq!(counts[&root][&target_size], BigUint::from(28u32));

        let drawer = WholeDrawer::new(&counts, &graph, root, Uniform);
        let first = drawer
            .draw_batch(&[(target_size, 28)], [7, 9])
            .expect("exhaustive uniform draw over skewed graph must succeed");
        let second = drawer
            .draw_batch(&[(target_size, 28)], [7, 9])
            .expect("repeated draw must succeed");

        assert_eq!(first.len(), 28);
        assert_eq!(first, second, "output order must be stable across runs");

        let lowered = first
            .into_iter()
            .map(|t| t.expr().to_string())
            .collect::<crate::utils::HashSet<_>>();
        assert_eq!(lowered.len(), 28, "all 28 lowered terms must be distinct");
    }

    #[test]
    fn exhaustive_cyclic_draw_both_policies() {
        // `a == b == (+ a b)` has 2 terms of size 1, 4 of size 3, and 16 of size 5 (22 total).
        let mut graph = EGraph::<Math, ()>::new(());
        let a = graph.add(math::sym("a"));
        let b = graph.add(math::sym("b"));
        let apb = graph.add(Math::Add([a, b]));
        graph.union(a, apb);
        graph.union(b, apb);
        graph.rebuild();

        let root = graph.find(apb);
        let counts = rooted_counts(22, &graph, root);
        assert_eq!(counts[&root][&5], BigUint::from(16u32));

        let count_terms = WholeDrawer::new(&counts, &graph, root, Count)
            .draw_batch(&[(5, 16)], [11, 13])
            .expect("count exhaustive cyclic draw");
        let uniform_terms = WholeDrawer::new(&counts, &graph, root, Uniform)
            .draw_batch(&[(5, 16)], [11, 13])
            .expect("uniform exhaustive cyclic draw");

        assert_eq!(count_terms.len(), 16);
        assert_eq!(uniform_terms.len(), 16);
        // Both drew all 16 distinct terms and sorted them identically.
        assert_eq!(count_terms, uniform_terms);
    }

    #[test]
    fn exhaustive_ternary_variable_split_draw() {
        use egg::SymbolLang;

        // `f(x, y, z)` where x = {a, g(a)}, y = {b, g(b)}, z = {c, g(c)}.
        // At root size 5, child sizes sum to 4 across 3 children:
        // (2,1,1), (1,2,1), (1,1,2) -> 3 splits.
        // Add a second leaf to each class so each size 1 has 2 terms and
        // size 2 has 2 terms: size 4 has 8 terms and size 5 has 24 (32 total).
        let mut graph = EGraph::<SymbolLang, ()>::new(());
        let mk_class = |eg: &mut EGraph<SymbolLang, ()>, p: &str, q: &str| {
            let l1 = eg.add(SymbolLang::leaf(p));
            let l2 = eg.add(SymbolLang::leaf(q));
            let g = eg.add(SymbolLang::new("g", vec![l1]));
            eg.union(l1, l2);
            eg.union(l1, g);
            l1
        };
        let x = mk_class(&mut graph, "a1", "a2");
        let y = mk_class(&mut graph, "b1", "b2");
        let z = mk_class(&mut graph, "c1", "c2");
        let root = graph.add(SymbolLang::new("f", vec![x, y, z]));
        graph.rebuild();

        let root = graph.find(root);
        let (_, counts) = whole::count(&graph, root, 32).unwrap();
        assert_eq!(counts[&root][&5], BigUint::from(24u32));

        let count_terms = WholeDrawer::new(&counts, &graph, root, Count)
            .draw_batch(&[(5, 24)], [3, 5])
            .expect("ternary count exhaustive draw");
        let uniform_terms = WholeDrawer::new(&counts, &graph, root, Uniform)
            .draw_batch(&[(5, 24)], [3, 5])
            .expect("ternary uniform exhaustive draw");

        assert_eq!(count_terms.len(), 24);
        assert_eq!(count_terms, uniform_terms);

        let lowered = count_terms
            .into_iter()
            .map(|t| t.expr().to_string())
            .collect::<crate::utils::HashSet<_>>();
        assert_eq!(lowered.len(), 24);
    }
}
