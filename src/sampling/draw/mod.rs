mod frontier;
mod trie;
mod whole;

use std::borrow::Borrow;

use egg::{Analysis, EGraph, Id, Language, RecExpr};
use num_bigint::BigUint;
use rand_chacha::ChaCha8Rng;
use thiserror::Error;

use crate::cli::Policy;
use crate::origin::OriginLang;
use crate::sampling;
use crate::sampling::weigher::{Choice, Weigher};
use crate::utils::{self, HashMap};

pub use frontier::FrontierPackage;
pub(super) use trie::DrawCursor;
use trie::SampledTrie;
pub use whole::WholePackage;

/// Connects a count table (`ClassHistograms` or `NovelTermCount`) to
/// [`Package`] and [`GraphDrawer`].
pub trait CountTable<L: Language, N: Analysis<L>>: Sized {
    fn root_histogram(&self, root: Id) -> Option<&HashMap<usize, BigUint>>;

    fn draw_root(
        &self,
        graph: &EGraph<L, N>,
        root: Id,
        size: usize,
        weigher: Weigher,
        cursor: &mut DrawCursor<'_>,
    ) -> RecExpr<OriginLang<L>>;
}

/// Draws root samples from an e-graph using a [`CountTable`].
pub(super) struct GraphDrawer<'a, 'b, L: Language, N: Analysis<L>, C> {
    counts: &'a C,
    graph: &'b EGraph<L, N>,
    root: Id,
    weigher: Weigher,
}

impl<'a, 'b, L: Language, N: Analysis<L>, C> GraphDrawer<'a, 'b, L, N, C> {
    pub(super) fn new(
        counts: &'a C,
        graph: &'b EGraph<L, N>,
        root: Id,
        weigher: Weigher,
    ) -> Self {
        Self {
            counts,
            graph,
            root: graph.find(root),
            weigher,
        }
    }
}

impl<L: Language, N: Analysis<L>, C: CountTable<L, N>> Drawer<L> for GraphDrawer<'_, '_, L, N, C> {
    fn root_histogram(&self) -> Option<&HashMap<usize, BigUint>> {
        self.counts.root_histogram(self.root)
    }

    fn draw_next(
        &self,
        size: usize,
        sampled: &mut SampledTrie,
        rng: &mut ChaCha8Rng,
    ) -> RecExpr<OriginLang<L>> {
        let mut cursor = DrawCursor::new(sampled, rng);
        self.counts
            .draw_root(self.graph, self.root, size, self.weigher, &mut cursor)
    }
}

/// Final e-graph and count tables for sample construction.
///
/// Construction consumes [`crate::eqsat::EqsatResult`] and discards its run metadata.
pub struct Package<L: Language, N: Analysis<L>, C> {
    egraph: EGraph<L, N>,
    counts: C,
    root: Id,
}

impl<L: Language, N: Analysis<L>, C: CountTable<L, N>> Package<L, N, C> {
    pub(super) fn build_with<F>(
        egraph: EGraph<L, N>,
        root: Id,
        count_fn: F,
    ) -> Result<(usize, Self), BigUint>
    where
        F: FnOnce(&EGraph<L, N>, Id) -> Result<(usize, C), BigUint>,
    {
        let root = egraph.find(root);
        let (max_size, counts) = count_fn(&egraph, root)?;
        counts.root_histogram(root).ok_or(BigUint::ZERO)?;
        Ok((
            max_size,
            Self {
                egraph,
                counts,
                root,
            },
        ))
    }
}

impl<L: Language, N: Analysis<L>, C: CountTable<L, N>> SamplePackage<L> for Package<L, N, C> {
    /// Root-term counts by size.
    ///
    /// # Panics
    ///
    /// Panics if package construction violated its root-histogram invariant.
    fn root_histogram(&self) -> &HashMap<usize, BigUint> {
        self.counts
            .root_histogram(self.root)
            .expect("root histogram present iff build returned Some")
    }

    fn draw_samples(
        &self,
        count: usize,
        policy: Policy,
        seed: [u64; 2],
    ) -> Result<Vec<RecExpr<OriginLang<L>>>, DrawingError> {
        GraphDrawer::new(&self.counts, &self.egraph, self.root, policy.into())
            .draw_for_policy(count, policy, seed)
    }
}

/// Draws size-targeted root samples from an e-graph.
trait Drawer<L: Language> {
    /// Histogram of extractable term sizes for the drawer's root class,
    /// or `None` if the root has no entries under this drawer's constraints.
    fn root_histogram(&self) -> Option<&HashMap<usize, BigUint>>;

    /// Draw one root term of `size` not yet present in `sampled`, recording its
    /// derivation path in `sampled`.
    ///
    /// Precondition: fewer than `root_histogram()[size]` terms have already
    /// been recorded in `sampled`.
    fn draw_next(
        &self,
        size: usize,
        sampled: &mut SampledTrie,
        rng: &mut ChaCha8Rng,
    ) -> RecExpr<OriginLang<L>>;

    /// Draw the requested number of distinct root terms at each size, without
    /// replacement.
    ///
    /// # Errors
    ///
    /// Errors if any requested size has fewer extractable terms than requested.
    fn draw_batch(
        &self,
        requests: &[(usize, u64)],
        seed: [u64; 2],
    ) -> Result<Vec<RecExpr<OriginLang<L>>>, DrawingError> {
        let hist = self.root_histogram();
        let feasible = requests.iter().all(|&(size, req)| {
            req == 0
                || hist
                    .and_then(|h| h.get(&size))
                    .is_some_and(|avail| u64::try_from(avail).ok().is_none_or(|a| a >= req))
        });
        if !feasible {
            return Err(DrawingError::InsufficientTerms);
        }

        let terms = requests
            .iter()
            .copied()
            .filter(|&(_, count)| count > 0)
            .flat_map(|(size, requested_count)| {
                let target = usize::try_from(requested_count).unwrap();
                let mut rng = utils::combined_rng([size as u64, seed[0], seed[1]]);
                let mut sampled = SampledTrie::new();
                let mut drawn = (0..target)
                    .map(|_| self.draw_next(size, &mut sampled, &mut rng))
                    .collect::<Vec<_>>();
                drawn.sort_unstable();
                debug_assert!(
                    drawn.windows(2).all(|pair| pair[0] != pair[1]),
                    "sampled terms must be pairwise distinct"
                );
                drawn
            })
            .collect();
        Ok(terms)
    }

    /// Returns a random (but stable) smallest root term.
    ///
    /// # Panics
    ///
    /// Panics if the root has no extractable terms under this drawer's
    /// constraints.
    fn smallest(&self) -> RecExpr<OriginLang<L>> {
        const SMALLEST_SEED: [u64; 2] = [0, 0];

        let size = *self
            .root_histogram()
            .and_then(|h| h.keys().min())
            .expect("root has at least one extractable term");
        self.draw_batch(&[(size, 1)], SMALLEST_SEED)
            .expect("smallest size has at least one term")
            .pop()
            .expect("batch of one returns one term")
    }

    /// Draw `count` samples according to `policy` from this drawer's root.
    fn draw_for_policy(
        &self,
        count: usize,
        policy: Policy,
        seed: [u64; 2],
    ) -> Result<Vec<RecExpr<OriginLang<L>>>, DrawingError> {
        if matches!(policy, Policy::Smallest) {
            return Ok(vec![self.smallest()]);
        }
        let histogram = self
            .root_histogram()
            .expect("root histogram present iff package built");
        let requests = sampling::greedy_distribute_alloc(count, histogram);
        self.draw_batch(&requests, seed)
    }
}

#[derive(Error, Debug)]
pub enum DrawingError {
    #[error("Insufficient terms")]
    InsufficientTerms,
}

pub trait SamplePackage<L: Language> {
    /// Log the stats about the root into stderr.
    fn log_root_counts(&self) {
        let mut sorted_hist = self.root_histogram().iter().collect::<Vec<_>>();
        sorted_hist.sort_unstable_by_key(|&(&size, _)| size);
        eprintln!("Terms in package:");
        for (k, v) in sorted_hist {
            eprintln!("{v} terms of size {k}");
        }
    }

    /// Draw `count` samples for specific size under a specific policy with a specific seed.
    ///
    /// # Errors
    ///
    /// Errors if the drawing fails and not enough terms could be sampled.
    fn draw_samples(
        &self,
        count: usize,
        policy: Policy,
        seed: [u64; 2],
    ) -> Result<Vec<RecExpr<OriginLang<L>>>, DrawingError>;

    fn root_histogram(&self) -> &HashMap<usize, BigUint>;
}

/// Draw each child subterm for a chosen production, splitting `child_budget`
/// across children `0..arity - 1` via suffix convolutions and propagating
/// residual trie capacity into each recursive call.
pub(super) fn draw_children<L, H, F>(
    weigher: Weigher,
    child_hists: &[H],
    child_budget: usize,
    active_rest: Option<&BigUint>,
    cursor: &mut DrawCursor<'_>,
    mut draw_child: F,
) -> Vec<RecExpr<OriginLang<L>>>
where
    L: Language,
    H: Borrow<HashMap<usize, BigUint>>,
    F: FnMut(usize, usize, Option<&BigUint>, &mut DrawCursor<'_>) -> RecExpr<OriginLang<L>>,
{
    let Some((last, init)) = child_hists.split_last() else {
        return Vec::new();
    };
    let mut drawn = Vec::with_capacity(child_hists.len());
    let mut remaining = child_budget;

    if !init.is_empty() {
        // Only suffixes `1..n` are read; a binary node (`init.len() == 1`)
        // reads `last` directly without allocating any convolution tables.
        let tail_suffix = if init.len() > 1 {
            sampling::suffix_convolutions(&child_hists[1..], child_budget)
        } else {
            Vec::new()
        };
        for (i, hist) in init.iter().enumerate() {
            let size_rest = cursor.active_rest(active_rest);
            let rest_hist = tail_suffix.get(i).unwrap_or_else(|| last.borrow());
            let mut choices = hist
                .borrow()
                .iter()
                .filter_map(|(&child_size, child_count)| {
                    let rest_size = remaining.checked_sub(child_size)?;
                    let rest_count = rest_hist.get(&rest_size)?;
                    (*rest_count != BigUint::ZERO)
                        .then(|| Choice::child_size(child_size, child_count, rest_count))
                })
                .collect::<Vec<_>>();
            choices.sort_unstable_by_key(|choice| choice.key);
            assert!(
                !choices.is_empty(),
                "chosen production has a feasible child-size split"
            );

            let chosen = choices[weigher.pick(&choices, size_rest, cursor)];
            cursor.step(chosen.key);
            remaining -= chosen.key;

            let rest_count = chosen.rest.expect("child-size choice carries suffix count");
            let child_rest = cursor.active_rest(size_rest).map(|rt| rest_count * rt);
            drawn.push(draw_child(i, chosen.key, child_rest.as_ref(), cursor));
        }
    }

    let next_rest = cursor.active_rest(active_rest);
    drawn.push(draw_child(init.len(), remaining, next_rest, cursor));
    drawn
}

#[cfg(test)]
pub(super) mod test_helpers {
    use egg::{EGraph, Id, Language};

    use crate::eqsat::EqsatResult;
    use crate::langs::math::{self, Math};

    /// Build `Add([a1 == a2, b1 == b2 == b3])` (6 distinct terms of size 3).
    pub(super) fn ab_add_graph() -> (EGraph<Math, ()>, Id) {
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
        (graph, root)
    }

    /// Build an [`EqsatResult`] by recording the boundary after `build_prev`
    /// and then applying `mutate_curr` before rebuilding.
    pub(super) fn eqsat_result_from_boundary<L: Language, S>(
        build_prev: impl FnOnce(&mut EGraph<L, ()>) -> (Id, S),
        mutate_curr: impl FnOnce(&mut EGraph<L, ()>, Id, S),
    ) -> EqsatResult<L, ()> {
        let mut graph = EGraph::<L, ()>::new(());
        graph.enable_union_event_recording();
        let (root, state) = build_prev(&mut graph);
        graph.rebuild();
        let prev_raw_node_count = graph.nodes().len();
        let prev_union_event_count = graph.union_event_count();

        mutate_curr(&mut graph, root, state);
        graph.rebuild();

        EqsatResult::new_for_tests(graph, root, prev_raw_node_count, prev_union_event_count)
    }

    /// Build the cyclic `a == (+ a b)` result whose previous boundary is the
    /// un-unioned graph (`a`, `b`, `(+ a b)`).
    pub(super) fn cyclic_add_eqsat_result() -> EqsatResult<Math, ()> {
        eqsat_result_from_boundary(
            |curr| {
                let a = curr.add(math::sym("a"));
                let b = curr.add(math::sym("b"));
                let apb = curr.add(Math::Add([a, b]));
                (apb, a)
            },
            |curr, apb, a| {
                curr.union(a, apb);
            },
        )
    }
}
