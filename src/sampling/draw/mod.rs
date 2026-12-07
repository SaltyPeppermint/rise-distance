mod frontier;
mod trie;
mod weigher;
mod whole;

use std::borrow::Borrow;

use egg::{Analysis, EGraph, Id, Language};
use num_bigint::BigUint;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;
use thiserror::Error;

use crate::cli::Policy;
use crate::origin::{Guide, GuideBuilder};
use crate::sampling::{self, INLINE_ARITY};
use crate::utils::{self, HashMap};

pub use frontier::FrontierPackage;
use trie::SampledTrie;
use weigher::{Choice, StreamVisitor, Weigher};
pub use whole::WholePackage;

use trie::DrawCursor;

/// Per-draw state bundling the local weighting policy, the without-replacement
/// trie cursor, and the output [`GuideBuilder`].
struct DrawSession<'a, L: Language> {
    weigher: Weigher,
    cursor: DrawCursor<'a>,
    out: GuideBuilder<L>,
}

impl<'a, L: Language> DrawSession<'a, L> {
    fn new(
        weigher: Weigher,
        sampled: &'a mut SampledTrie,
        rng: &'a mut ChaCha8Rng,
        capacity: usize,
    ) -> Self {
        Self {
            weigher,
            cursor: DrawCursor::new(sampled, rng),
            out: GuideBuilder::with_capacity(capacity),
        }
    }

    fn finish(self) -> Guide<L> {
        self.out.finish()
    }

    fn active_rest<'r>(&self, rest_total: Option<&'r BigUint>) -> Option<&'r BigUint> {
        self.cursor.active_rest(rest_total)
    }

    fn step(&mut self, key: usize) {
        self.cursor.step(key);
    }

    fn pick_streaming<T, V>(&mut self, rest_total: Option<&BigUint>, visit: V) -> (usize, T)
    where
        V: FnMut(&mut StreamVisitor<'_, '_, T>),
    {
        self.weigher
            .pick_streaming(rest_total, &mut self.cursor, visit)
    }

    /// Draw each child subterm for a chosen e-node, splitting `child_budget`
    /// across children `0..arity - 1` via suffix convolutions, then push the
    /// reconstructed e-node into `self.out` under `canon_id`.
    fn draw_node<H, F>(
        &mut self,
        node: &L,
        canon_id: Id,
        child_hists: &[H],
        child_budget: usize,
        active_rest: Option<&BigUint>,
        mut draw_child: F,
    ) -> Id
    where
        H: Borrow<HashMap<usize, BigUint>>,
        F: FnMut(usize, Id, usize, Option<&BigUint>, &mut Self) -> Id,
    {
        let children_ids = node.children();
        let child_ids = if let Some((last, init)) = child_hists.split_last() {
            let mut drawn = SmallVec::<[Id; INLINE_ARITY]>::with_capacity(child_hists.len());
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
                    let size_rest = self.active_rest(active_rest);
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
                        .collect::<SmallVec<[Choice<'_>; 16]>>();
                    choices.sort_unstable_by_key(|choice| choice.key);
                    assert!(
                        !choices.is_empty(),
                        "chosen production has a feasible child-size split"
                    );

                    let chosen = choices[self.weigher.pick(&choices, size_rest, &mut self.cursor)];
                    drop(choices);
                    self.step(chosen.key);
                    remaining -= chosen.key;

                    let child_rest = self.active_rest(size_rest).map(|rt| chosen.rest * rt);
                    drawn.push(draw_child(
                        i,
                        children_ids[i],
                        chosen.key,
                        child_rest.as_ref(),
                        self,
                    ));
                }
            }

            let next_rest = self.active_rest(active_rest);
            let last_idx = init.len();
            drawn.push(draw_child(
                last_idx,
                children_ids[last_idx],
                remaining,
                next_rest,
                self,
            ));
            drawn
        } else {
            SmallVec::new()
        };

        let mut child_ids = child_ids.into_iter();
        let out_node = node
            .clone()
            .map_children(|_| child_ids.next().expect("child count matches arity"));
        self.out.push(out_node, canon_id)
    }
}

/// Connects a count table (`ClassHistograms` or `NovelTermCount`) to
/// [`Package`] and [`GraphDrawer`].
trait CountTable<L: Language, N: Analysis<L>>: Sized {
    fn root_histogram(&self, root: Id) -> Option<&HashMap<usize, BigUint>>;

    fn draw_root(
        &self,
        graph: &EGraph<L, N>,
        root: Id,
        size: usize,
        session: &mut DrawSession<'_, L>,
    );
}

/// Draws root samples from an e-graph using a [`CountTable`].
struct GraphDrawer<'a, 'b, L: Language, N: Analysis<L>, C> {
    counts: &'a C,
    graph: &'b EGraph<L, N>,
    root: Id,
    weigher: Weigher,
}

impl<'a, 'b, L: Language, N: Analysis<L>, C> GraphDrawer<'a, 'b, L, N, C> {
    fn new(counts: &'a C, graph: &'b EGraph<L, N>, root: Id, weigher: Weigher) -> Self {
        Self {
            counts,
            graph,
            root: graph.find(root),
            weigher,
        }
    }
}

impl<L: Language, N: Analysis<L>, C: CountTable<L, N>> GraphDrawer<'_, '_, L, N, C> {
    fn root_histogram(&self) -> Option<&HashMap<usize, BigUint>> {
        self.counts.root_histogram(self.root)
    }

    fn draw_next(&self, size: usize, sampled: &mut SampledTrie, rng: &mut ChaCha8Rng) -> Guide<L> {
        let mut session = DrawSession::new(self.weigher, sampled, rng, size);
        self.counts
            .draw_root(self.graph, self.root, size, &mut session);
        session.finish()
    }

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
    ) -> Result<Vec<Guide<L>>, DrawingError> {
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
    fn smallest(&self) -> Guide<L> {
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
    ) -> Result<Vec<Guide<L>>, DrawingError> {
        if matches!(policy, Policy::Smallest) {
            return Ok(vec![self.smallest()]);
        }
        let histogram = self
            .root_histogram()
            .expect("root histogram present iff package built");
        let requests = greedy_distribute_alloc(count, histogram);
        self.draw_batch(&requests, seed)
    }
}

/// Greedily allocate up to `count` sample requests across ascending sizes in
/// `histogram`.
fn greedy_distribute_alloc(count: usize, histogram: &HashMap<usize, BigUint>) -> Vec<(usize, u64)> {
    let mut sizes = histogram.keys().copied().collect::<Vec<_>>();
    sizes.sort_unstable();

    let mut remaining = u64::try_from(count).unwrap();
    let mut requests = Vec::new();
    for size in sizes {
        if remaining == 0 {
            break;
        }
        let available = u64::try_from(&histogram[&size]).unwrap_or(u64::MAX);
        let take = remaining.min(available);
        if take > 0 {
            requests.push((size, take));
            remaining -= take;
        }
    }
    requests
}

/// Borrowed e-graph and count tables for sample construction.
pub struct Package<'a, L: Language, N: Analysis<L>, C> {
    egraph: &'a EGraph<L, N>,
    counts: C,
    root: Id,
}

impl<'a, L: Language, N: Analysis<L>, C> Package<'a, L, N, C> {
    fn build_with<F>(
        egraph: &'a EGraph<L, N>,
        root: Id,
        count_fn: F,
    ) -> Result<(usize, Self), BigUint>
    where
        C: CountTable<L, N>,
        F: FnOnce(&EGraph<L, N>, Id) -> Result<(usize, C), BigUint>,
    {
        let root = egraph.find(root);
        let (max_size, counts) = count_fn(egraph, root)?;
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

impl<L: Language, N: Analysis<L>, C: CountTable<L, N>> SamplePackage<L> for Package<'_, L, N, C> {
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
    ) -> Result<Vec<Guide<L>>, DrawingError> {
        GraphDrawer::new(&self.counts, self.egraph, self.root, policy.into())
            .draw_for_policy(count, policy, seed)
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
    ) -> Result<Vec<Guide<L>>, DrawingError>;

    fn root_histogram(&self) -> &HashMap<usize, BigUint>;
}

#[cfg(test)]
mod test_helpers {
    use egg::{EGraph, Id, Language};

    use crate::eqsat::EqsatResult;
    use crate::langs::math::{self, Math};
    use crate::previous::PrevSnapshot;

    /// Build an [`EqsatResult`] by capturing the snapshot after `build_prev`
    /// and then applying `mutate_curr` before rebuilding.
    pub fn eqsat_result_from_boundary<L: Language, S>(
        build_prev: impl FnOnce(&mut EGraph<L, ()>) -> (Id, S),
        mutate_curr: impl FnOnce(&mut EGraph<L, ()>, Id, S),
    ) -> EqsatResult<L, ()> {
        let mut graph = EGraph::<L, ()>::new(());
        let (root, state) = build_prev(&mut graph);
        graph.rebuild();
        let prev_snapshot = PrevSnapshot::capture(&graph);

        mutate_curr(&mut graph, root, state);
        graph.rebuild();

        EqsatResult::new_for_tests(graph, root, prev_snapshot)
    }

    /// Build the cyclic `a == (+ a b)` result whose previous boundary is the
    /// un-unioned graph (`a`, `b`, `(+ a b)`).
    pub fn cyclic_add_eqsat_result() -> EqsatResult<Math, ()> {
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
