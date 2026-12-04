use egg::{Analysis, EGraph, Id, Language};
use num_bigint::BigUint;
use smallvec::SmallVec;

use super::weigher::{Choice, Weigher};
use super::whole::WholeContext;
use super::{CountTable, DrawCursor, Package, draw_node};
use crate::eqsat::EqsatResult;
use crate::origin::GuideBuilder;
use crate::previous::PrevId;
use crate::sampling::count::novel::NovelTermCount;
use crate::sampling::{self, INLINE_ARITY};
use crate::utils::HashMap;

/// Draws frontier terms without replacement using the supplied local weighting
/// policy and a pre-order [`super::SampledTrie`] of previously drawn derivations.
///
/// `Count` weights each remaining branch proportionally to its unsampled
/// completions, giving exact uniform sampling without replacement. `Uniform`
/// gives every non-exhausted local choice equal weight.
struct FrontierContext<'a, 'g, L: Language, N: Analysis<L>> {
    counts: &'a NovelTermCount,
    graph: &'g EGraph<L, N>,
    weigher: Weigher,
}

impl<L: Language, N: Analysis<L>> FrontierContext<'_, '_, L, N> {
    fn histogram(&self, child: Id, state: State) -> Option<&HashMap<usize, BigUint>> {
        let canon = self.graph.find(child);
        match state {
            State::Novel => self.counts.novel_histogram(canon),
            State::SharedWith(prev) => self.counts.joint_histogram(canon, prev),
        }
    }

    fn make_branch(
        &self,
        curr: Id,
        node_idx: usize,
        child_states: SmallVec<[State; INLINE_ARITY]>,
        child_budget: usize,
    ) -> Option<Branch<'_>> {
        let child_hists = self.graph[curr].nodes[node_idx]
            .children()
            .iter()
            .copied()
            .zip(child_states.iter().copied())
            .map(|(child, state)| self.histogram(child, state))
            .collect::<Option<SmallVec<[_; INLINE_ARITY]>>>()?;
        let count = sampling::convolve_at(&child_hists, child_budget)?;
        Some(Branch {
            node_idx,
            child_states,
            count,
            child_hists,
        })
    }

    /// Construct a term in `state` using only feasible frontier productions
    /// that still have unsampled completions in `cursor`.
    fn construct(
        &self,
        id: Id,
        size: usize,
        state: State,
        rest_total: Option<&BigUint>,
        cursor: &mut DrawCursor<'_>,
        out: &mut GuideBuilder<L>,
    ) -> Id {
        let curr = self.graph.find(id);
        if matches!(state, State::SharedWith(_)) && self.counts.is_unchanged(curr) {
            return WholeContext::new(self.counts.unchanged_whole(), self.graph, self.weigher)
                .construct(curr, size, rest_total, cursor, out);
        }
        let active_rest = cursor.active_rest(rest_total);

        let branches = self.branches(curr, size, state);
        assert!(
            !branches.is_empty(),
            "frontier state has at least one feasible production"
        );

        let choices = branches
            .iter()
            .enumerate()
            .map(|(branch_idx, branch)| Choice::branch(branch_idx, &branch.count))
            .collect::<Vec<_>>();
        let branch_idx = self.weigher.pick(&choices, active_rest, cursor);
        cursor.step(branch_idx);

        let branch = &branches[branch_idx];
        draw_node(
            &self.graph[curr].nodes[branch.node_idx],
            curr,
            self.weigher,
            &branch.child_hists,
            size - 1,
            active_rest,
            cursor,
            out,
            |i, child_id, child_size, child_rest, cur, out| {
                self.construct(
                    child_id,
                    child_size,
                    branch.child_states[i],
                    child_rest,
                    cur,
                    out,
                )
            },
        )
    }

    fn branches(&self, curr: Id, size: usize, state: State) -> Vec<Branch<'_>> {
        match state {
            State::Novel => self.novel_branches(curr, size),
            State::SharedWith(prev) => self.shared_branches(curr, size, prev),
        }
    }

    fn shared_branches(&self, curr: Id, size: usize, prev: PrevId) -> Vec<Branch<'_>> {
        self.counts
            .prev_nodes_of(prev)
            .iter()
            .filter_map(|pn| {
                let child_states = pn
                    .prev_children
                    .iter()
                    .copied()
                    .map(State::SharedWith)
                    .collect();
                self.make_branch(curr, pn.node_idx, child_states, size - 1)
            })
            .collect()
    }

    fn novel_branches(&self, curr: Id, size: usize) -> Vec<Branch<'_>> {
        self.graph[curr]
            .nodes
            .iter()
            .enumerate()
            .flat_map(|(node_idx, node)| {
                let slot_options = node.children().iter().map(|&child| {
                    std::iter::once(State::Novel).chain(
                        self.counts
                            .cover_of(self.graph.find(child))
                            .iter()
                            .copied()
                            .map(State::SharedWith),
                    )
                });

                cartesian_product(slot_options)
                    .into_iter()
                    .filter(move |profile| !self.completes_prev_node(curr, node_idx, profile))
                    .filter_map(move |child_states| {
                        self.make_branch(curr, node_idx, child_states, size - 1)
                    })
            })
            .collect()
    }

    fn completes_prev_node(&self, curr: Id, node_idx: usize, profile: &[State]) -> bool {
        let Some(prev_children) = profile
            .iter()
            .map(|state| match state {
                State::Novel => None,
                State::SharedWith(pc) => Some(*pc),
            })
            .collect::<Option<SmallVec<[PrevId; INLINE_ARITY]>>>()
        else {
            return false;
        };
        self.counts
            .completes_prev_node(curr, node_idx, &prev_children)
    }
}

impl<L: Language, N: Analysis<L>> CountTable<L, N> for NovelTermCount {
    fn root_histogram(&self, root: Id) -> Option<&HashMap<usize, BigUint>> {
        self.novel_histogram(root)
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
        FrontierContext {
            counts: self,
            graph,
            weigher,
        }
        .construct(root, size, State::Novel, Some(&BigUint::ONE), cursor, out);
    }
}

/// Whether an extraction is novel or shared with one previous e-class.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Novel,
    SharedWith(PrevId),
}

/// One feasible root-production/profile choice at a `(class, size, state)`.
struct Branch<'a> {
    node_idx: usize,
    child_states: SmallVec<[State; INLINE_ARITY]>,
    count: BigUint,
    child_hists: SmallVec<[&'a HashMap<usize, BigUint>; INLINE_ARITY]>,
}

/// Cartesian product over an iterator of per-slot option iterators.
/// For zero slots, returns `[[]]` (a single empty combination).
fn cartesian_product<T, S, I>(slots: I) -> Vec<SmallVec<[T; INLINE_ARITY]>>
where
    T: Copy,
    S: IntoIterator<Item = T>,
    I: IntoIterator<Item = S>,
{
    let mut combos = vec![SmallVec::new()];
    for slot in slots {
        let options = slot.into_iter().collect::<SmallVec<[T; 4]>>();
        if options.is_empty() {
            return Vec::new();
        }
        let mut next = Vec::with_capacity(combos.len() * options.len());
        for prefix in &combos {
            for &opt in &options {
                let mut combo = prefix.clone();
                combo.push(opt);
                next.push(combo);
            }
        }
        combos = next;
    }
    combos
}

/// Borrowed e-graph and complete count tables for frontier sample construction.
pub type FrontierPackage<'a, L, N> = Package<'a, L, N, NovelTermCount>;

impl<'a, L: Language, N: Analysis<L>> FrontierPackage<'a, L, N> {
    /// Build a package ending at the smallest novel root size that makes at
    /// least `min_extractable` novel terms available.
    ///
    /// Steps `L = min_size(root), min_size(root) + 1, ...` incrementally using
    /// shortest-path context costs and stops at the exact acyclic max size (if
    /// finite) or immediately when `root` is unchanged from `prev`. See
    /// `docs/frontier_counting.md`.
    ///
    /// # Errors
    ///
    /// Returns `Err(found)` with the number of novel terms found if the graph
    /// has fewer than `min_extractable` novel terms or package assembly fails.
    pub fn build(
        result: &'a EqsatResult<L, N>,
        min_extractable: usize,
    ) -> Result<(usize, Self), BigUint> {
        Self::build_with(result.curr(), result.root(), |eg, r| {
            NovelTermCount::build(eg, result.prev_snapshot(), r, min_extractable)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{GraphDrawer, SamplePackage, test_helpers};
    use super::*;
    use crate::langs::math::{self, Math};
    use crate::previous::PrevSnapshot;
    use Weigher::{Count, Uniform};

    type FrontierDrawer<'a, 'g, L, N> = GraphDrawer<'a, 'g, L, N, NovelTermCount>;

    #[test]
    fn build_runs_analysis_at_kth_novel_size() {
        // Unioning `a` with the root of (+ a b) creates a cycle: the root
        // class extracts a, (+ a b), (+ (+ a b) b), ... (sizes 1, 3, 5, ...).
        // `a` and (+ a b) already exist in prev, so the novel sizes are
        // 5, 7, 9, ... asking for 3 sizes must yield max_size = 9.
        let result = test_helpers::cyclic_add_eqsat_result();
        let (used_max_size, package) =
            FrontierPackage::build(&result, 3).expect("build should succeed");

        assert_eq!(used_max_size, 9);
        let mut keys = package.root_histogram().keys().copied().collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(keys, vec![5, 7, 9]);
        assert!(
            package
                .root_histogram()
                .values()
                .all(|c| *c == BigUint::from(1u32))
        );
    }

    #[test]
    fn independent_frontier_draw_picks_only_frontier_term() {
        // prev: a, b, ln(a) (no union).
        // curr: same plus union(a, b). Now ln(b) is extractable from curr's
        // root but not from any prev class.
        let mut curr = EGraph::<Math, ()>::new(());
        let a = curr.add(math::sym("a"));
        let b = curr.add(math::sym("b"));
        let root = curr.add(Math::Ln(a));
        curr.rebuild();
        let prev = PrevSnapshot::capture(&curr);
        let _ = b;

        curr.union(a, b);
        curr.rebuild();

        let (_, novel) = NovelTermCount::build(&curr, &prev, root, 1).unwrap();
        let drawer = FrontierDrawer::new(&novel, &curr, root, Count);

        for seed in 0..50_u64 {
            let terms = drawer.draw_batch(&[(2, 1)], [seed, 0]).unwrap();
            let term = terms[0].expr().to_string();
            assert_eq!(term, "(ln b)", "got non-frontier sample: {term}");
        }
    }

    #[test]
    fn independent_frontier_possible_size_excludes_old_terms() {
        // prev: a, b, ln(a) with a == ln(a) (so size 1 is old).
        // curr: also union(a, b) so ln(b) is novel at size 2, while size 1
        // only contains old leaves.
        let mut curr = EGraph::<Math, ()>::new(());
        let a = curr.add(math::sym("a"));
        let b = curr.add(math::sym("b"));
        let root = curr.add(Math::Ln(a));
        curr.union(a, root);
        curr.rebuild();
        let prev = PrevSnapshot::capture(&curr);

        curr.union(a, b);
        curr.rebuild();

        let (_, novel) = NovelTermCount::build(&curr, &prev, root, 1).unwrap();
        let drawer = FrontierDrawer::new(&novel, &curr, root, Count);

        assert!(drawer.draw_batch(&[(1, 1)], [0, 0]).is_err());
        assert!(drawer.draw_batch(&[(2, 1)], [0, 0]).is_ok());
    }

    #[test]
    fn frontier_exhaustive_draw_both_policies_and_stable_order() {
        // prev: Add(a, b) with a, b, c distinct.
        // curr: union(a, b) and union(a, c) -> Add(M, M) has 9 terms of size 3;
        // only Add(a, b) existed in prev, so 8 novel terms exist.
        let mut curr = EGraph::<Math, ()>::new(());
        let a = curr.add(math::sym("a"));
        let b = curr.add(math::sym("b"));
        let c = curr.add(math::sym("c"));
        let root = curr.add(Math::Add([a, b]));
        curr.rebuild();
        let prev = PrevSnapshot::capture(&curr);

        curr.union(a, b);
        curr.union(a, c);
        curr.rebuild();

        let root = curr.find(root);
        let (_, novel) = NovelTermCount::build(&curr, &prev, root, 8).unwrap();
        assert_eq!(
            novel.novel_histogram(root).unwrap()[&3],
            BigUint::from(8u32)
        );

        let count_terms = FrontierDrawer::new(&novel, &curr, root, Count)
            .draw_batch(&[(3, 8)], [4, 2])
            .expect("frontier count exhaustive draw");
        let uniform_terms = FrontierDrawer::new(&novel, &curr, root, Uniform)
            .draw_batch(&[(3, 8)], [4, 2])
            .expect("frontier uniform exhaustive draw");

        assert_eq!(count_terms.len(), 8);
        assert_eq!(count_terms, uniform_terms);

        let lowered = count_terms
            .iter()
            .map(|t| t.expr().to_string())
            .collect::<Vec<_>>();
        assert!(!lowered.contains(&"(+ a b)".to_owned()));
        let unique = lowered
            .iter()
            .cloned()
            .collect::<crate::utils::HashSet<_>>();
        assert_eq!(unique.len(), 8);
    }

    #[test]
    fn frontier_skewed_uniform_draw_succeeds_without_rejection() {
        // prev: a single leaf `old` under a 10-step chain of `cos`, plus `sin(s)`.
        // curr: union 16 fresh leaves `n0..n15` into `old` so the deep branch
        // has 16 novel terms while each intermediate level gets 1 novel term via
        // a newly unioned `sin(new_i)` branch -> skewed cardinality under Uniform.
        let mut curr = EGraph::<Math, ()>::new(());
        let old = curr.add(math::sym("old"));
        let mut cur = old;
        let mut old_spine = Vec::new();
        for i in 0..10 {
            let s = curr.add(math::sym(&format!("s{i}")));
            let cos_node = curr.add(Math::Cos(cur));
            let sin_node = curr.add(Math::Sin(s));
            curr.union(cos_node, sin_node);
            old_spine.push((cos_node, s));
            cur = cos_node;
        }
        curr.rebuild();
        let prev = curr.clone();
        let prev_snap = PrevSnapshot::capture(&curr);

        for i in 0..16 {
            let fresh = curr.add(math::sym(&format!("n{i}")));
            curr.union(old, fresh);
        }
        // Make each level's `sin` branch also have a single novel term of
        // matching size by unioning a fresh leaf into `s9` (root-level sin has
        // size 2, not size 11). Instead build a matching-size novel branch at
        // every level on top of `s0` so all novel terms have size 11.
        let mut chain_leaf = curr.add(math::sym("fresh_s"));
        for &(level_class, _) in &old_spine {
            let branch = curr.add(Math::Sin(chain_leaf));
            curr.union(level_class, branch);
            chain_leaf = curr.add(Math::Ln(chain_leaf));
        }
        curr.rebuild();

        let root = curr.find(cur);
        let target_size = 11;
        let (_, novel) = NovelTermCount::build(&curr, &prev_snap, root, 26).unwrap();
        // 16 deep `cos^10(n_i)` + 10 narrow `cos^k(sin(ln^...))` = 26 novel terms.
        assert_eq!(
            novel.novel_histogram(root).unwrap()[&target_size],
            BigUint::from(26u32)
        );

        let uniform_first = FrontierDrawer::new(&novel, &curr, root, Uniform)
            .draw_batch(&[(target_size, 26)], [17, 19])
            .expect("skewed frontier uniform draw must succeed");
        let uniform_second = FrontierDrawer::new(&novel, &curr, root, Uniform)
            .draw_batch(&[(target_size, 26)], [17, 19])
            .expect("repeated skewed frontier uniform draw must succeed");

        assert_eq!(uniform_first.len(), 26);
        assert_eq!(uniform_first, uniform_second);
        for term in &uniform_first {
            assert!(
                prev.lookup_expr(term.expr()).is_none(),
                "drawn term must be absent from prev"
            );
        }
    }

    #[test]
    fn frontier_draw_delegates_unchanged_cyclic_subgraph() {
        // `u` is an unchanged cyclic subgraph: u = {a, ln(u)} (1 term per size >= 1).
        // `v` changes: prev has {b}, curr unions {b, c}.
        // `root = (+ u v)` has novel terms `(+ ln^k(a) c)` (1 per size >= 3).
        let mut curr = EGraph::<Math, ()>::new(());
        let a = curr.add(math::sym("a"));
        let ln_a = curr.add(Math::Ln(a));
        curr.union(a, ln_a);
        let b = curr.add(math::sym("b"));
        let c = curr.add(math::sym("c"));
        let root = curr.add(Math::Add([a, b]));
        curr.rebuild();
        let prev = curr.clone();
        let prev_snap = PrevSnapshot::capture(&curr);

        curr.union(b, c);
        curr.rebuild();

        let root = curr.find(root);
        let (used_size, novel) = NovelTermCount::build(&curr, &prev_snap, root, 4).unwrap();
        assert_eq!(used_size, 6);
        assert!(novel.is_unchanged(curr.find(a)));

        let requests = [(3, 1), (4, 1), (5, 1), (6, 1)];
        let count_terms = FrontierDrawer::new(&novel, &curr, root, Count)
            .draw_batch(&requests, [5, 7])
            .expect("count draw through unchanged cyclic child");
        let uniform_terms = FrontierDrawer::new(&novel, &curr, root, Uniform)
            .draw_batch(&requests, [5, 7])
            .expect("uniform draw through unchanged cyclic child");

        assert_eq!(count_terms, uniform_terms);
        let rendered = count_terms
            .iter()
            .map(|t| t.expr().to_string())
            .collect::<Vec<_>>();
        assert_eq!(
            rendered,
            vec![
                "(+ a c)",
                "(+ (ln a) c)",
                "(+ (ln (ln a)) c)",
                "(+ (ln (ln (ln a))) c)",
            ]
        );
        for term in &count_terms {
            assert!(prev.lookup_expr(term.expr()).is_none());
        }
    }

    #[test]
    fn frontier_eqsat_with_constant_fold_pruning_draws_valid_novel_terms() {
        use crate::cli::Policy;
        use crate::eqsat::EqsatConfig;
        use crate::langs::math::ConstantFold;

        let start: egg::RecExpr<Math> = "(+ (* x 0) (+ y 1))".parse().unwrap();
        let rules = [
            egg::rewrite!("mul-zero"; "(* ?a 0)" => "0"),
            egg::rewrite!("add-zero-l"; "(+ 0 ?a)" => "?a"),
            egg::rewrite!("add-zero-r"; "(+ ?a 0)" => "?a"),
            egg::rewrite!("add-comm"; "(+ ?a ?b)" => "(+ ?b ?a)"),
            egg::rewrite!("add-0-intro"; "?a" => "(+ ?a 0)"),
        ];
        let config = EqsatConfig {
            max_iters: 4,
            max_nodes: 500,
            max_time: 10.0,
            max_memory: None,
            print_success_iters: false,
        };
        let result = config
            .run::<Math, ConstantFold, _>(&start, rules.iter(), true)
            .expect("eqsat should produce a distinct previous boundary");

        let (_max_size, package) = FrontierPackage::build(&result, 20)
            .expect("frontier package should succeed under ConstantFold pruning");
        let count_samples = package
            .draw_samples(20, Policy::Count, [1, 2])
            .expect("Count draw succeeds");
        let uniform_samples = package
            .draw_samples(20, Policy::Uniform, [1, 2])
            .expect("Uniform draw succeeds");
        assert_eq!(count_samples.len(), 20);
        assert_eq!(uniform_samples.len(), 20);

        let root_canon = result.curr().find(result.root());
        for guide in count_samples.iter().chain(&uniform_samples) {
            assert_eq!(
                result.curr().lookup_expr(guide.expr()),
                Some(root_canon),
                "drawn term {} must belong to curr root",
                guide.expr()
            );
        }
    }
}
