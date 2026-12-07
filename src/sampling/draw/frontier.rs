use egg::{Analysis, EGraph, Id, Language};
use num_bigint::BigUint;
use smallvec::SmallVec;

use super::weigher::StreamVisitor;
use super::whole::WholeContext;
use super::{CountTable, DrawSession, Package};
use crate::eqsat::EqsatResult;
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
}

impl<L: Language, N: Analysis<L>> FrontierContext<'_, '_, L, N> {
    /// Construct a term in `state` using only feasible frontier productions
    /// that still have unsampled completions in `session`.
    fn construct(
        &self,
        id: Id,
        size: usize,
        state: State,
        rest_total: Option<&BigUint>,
        session: &mut DrawSession<'_, L>,
    ) -> Id {
        let curr = self.graph.find(id);
        if matches!(state, State::SharedWith(_)) && self.counts.is_unchanged(curr) {
            return WholeContext::new(self.counts.unchanged_whole(), self.graph)
                .construct(curr, size, rest_total, session);
        }
        let active_rest = session.active_rest(rest_total);

        let (branch_idx, branch) = session.pick_streaming(active_rest, |visitor| match state {
            State::Novel => self.visit_novel_branches(curr, size, visitor),
            State::SharedWith(prev) => self.visit_shared_branches(curr, size, prev, visitor),
        });
        session.step(branch_idx);

        session.draw_node(
            &self.graph[curr].nodes[branch.node_idx],
            curr,
            &branch.child_hists,
            size - 1,
            active_rest,
            |i, child_id, child_size, child_rest, sess| {
                self.construct(
                    child_id,
                    child_size,
                    branch.child_states[i],
                    child_rest,
                    sess,
                )
            },
        )
    }

    fn visit_shared_branches<'a>(
        &'a self,
        curr: Id,
        size: usize,
        prev: PrevId,
        visitor: &mut StreamVisitor<'_, '_, Branch<'a>>,
    ) {
        let child_budget = size - 1;
        let mut branch_idx = 0usize;
        for pn in self.counts.prev_nodes_of(prev) {
            let Some(child_hists) = self.graph[curr].nodes[pn.node_idx]
                .children()
                .iter()
                .copied()
                .zip(pn.prev_children.iter().copied())
                .map(|(child, pc)| self.counts.joint_histogram(self.graph.find(child), pc))
                .collect::<Option<SmallVec<[_; INLINE_ARITY]>>>()
            else {
                continue;
            };
            let Some(count) = sampling::convolve_at(&child_hists, child_budget) else {
                continue;
            };
            let branch = Branch {
                node_idx: pn.node_idx,
                child_states: pn
                    .prev_children
                    .iter()
                    .copied()
                    .map(State::SharedWith)
                    .collect(),
                child_hists,
            };
            let idx = branch_idx;
            branch_idx += 1;
            if visitor.visit(idx, &count, branch) {
                return;
            }
        }
    }

    fn visit_novel_branches<'a>(
        &'a self,
        curr: Id,
        size: usize,
        visitor: &mut StreamVisitor<'_, '_, Branch<'a>>,
    ) {
        let child_budget = size - 1;
        let mut branch_idx = 0usize;

        for (node_idx, node) in self.graph[curr].nodes.iter().enumerate() {
            let children = node.children();
            if children.is_empty() {
                if child_budget != 0 || self.completes_prev_node(curr, node_idx, &[]) {
                    continue;
                }
                let idx = branch_idx;
                branch_idx += 1;
                let branch = Branch {
                    node_idx,
                    child_states: SmallVec::new(),
                    child_hists: SmallVec::new(),
                };
                if visitor.visit(idx, &BigUint::ONE, branch) {
                    return;
                }
                continue;
            }

            // Pre-resolve existing histograms per child slot so missing states
            // are pruned before enumerating combinations.
            let Some(slot_options) = children
                .iter()
                .map(|&child| {
                    let canon = self.graph.find(child);
                    let opts: SmallVec<[SlotOption<'a>; 8]> = self
                        .counts
                        .novel_histogram(canon)
                        .map(|h| (State::Novel, h))
                        .into_iter()
                        .chain(self.counts.cover_of(canon).iter().filter_map(|&pc| {
                            self.counts
                                .joint_histogram(canon, pc)
                                .map(|h| (State::SharedWith(pc), h))
                        }))
                        .collect();
                    (!opts.is_empty()).then_some(opts)
                })
                .collect::<Option<SmallVec<[_; INLINE_ARITY]>>>()
            else {
                continue;
            };

            // Zero-allocation lexicographic odometer over `slot_options`.
            let mut odometer = SmallVec::<[usize; INLINE_ARITY]>::from_elem(0, slot_options.len());
            loop {
                let (child_states, child_hists): (ChildStates, ChildHists<'a>) = odometer
                    .iter()
                    .enumerate()
                    .map(|(slot, &opt_idx)| slot_options[slot][opt_idx])
                    .unzip();

                if !self.completes_prev_node(curr, node_idx, &child_states)
                    && let Some(count) = sampling::convolve_at(&child_hists, child_budget)
                {
                    let idx = branch_idx;
                    branch_idx += 1;
                    let branch = Branch {
                        node_idx,
                        child_states,
                        child_hists,
                    };
                    if visitor.visit(idx, &count, branch) {
                        return;
                    }
                }

                if !advance_odometer(&mut odometer, &slot_options) {
                    break;
                }
            }
        }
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
        session: &mut DrawSession<'_, L>,
    ) {
        FrontierContext {
            counts: self,
            graph,
        }
        .construct(root, size, State::Novel, Some(&BigUint::ONE), session);
    }
}

/// Whether an extraction is novel or shared with one previous e-class.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Novel,
    SharedWith(PrevId),
}

type SlotOption<'a> = (State, &'a HashMap<usize, BigUint>);
type ChildStates = SmallVec<[State; INLINE_ARITY]>;
type ChildHists<'a> = SmallVec<[&'a HashMap<usize, BigUint>; INLINE_ARITY]>;

/// One feasible root-production/profile choice at a `(class, size, state)`.
struct Branch<'a> {
    node_idx: usize,
    child_states: ChildStates,
    child_hists: ChildHists<'a>,
}

/// Advance a lexicographic odometer in place, returning `false` when it wraps.
fn advance_odometer<T>(odometer: &mut [usize], slots: &[SmallVec<[T; 8]>]) -> bool {
    for (idx, opts) in odometer.iter_mut().zip(slots).rev() {
        *idx += 1;
        if *idx < opts.len() {
            return true;
        }
        *idx = 0;
    }
    false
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
    use super::super::weigher::Weigher::{Count, Uniform};
    use super::super::{GraphDrawer, SamplePackage, test_helpers};
    use super::*;
    use crate::langs::math::{self, Math};
    use crate::previous::PrevSnapshot;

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
