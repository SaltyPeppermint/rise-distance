//! Compact lookup index and rolling boundary snapshots for an earlier e-graph state.

use egg::{Analysis, EGraph, Id, IterationData, Language, Runner};
use foldhash::fast::FixedState;
use serde::Serialize;

use crate::utils::HashMap;

/// Opaque canonical class identifier from the previous e-graph boundary.
///
/// Distinct from current-graph [`Id`]s so current and previous classes cannot
/// be swapped or used to index the wrong e-graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PrevId(Id);

impl PrevId {
    /// Underlying e-node child id for translating a current e-node before
    /// querying [`PreviousLookup`].
    #[must_use]
    pub(crate) const fn raw(self) -> Id {
        self.0
    }
}

/// The lookup behavior novelty matching needs from the previous state.
pub(crate) trait PreviousLookup<L: Language> {
    fn lookup(&self, node: L) -> Option<PrevId>;
}

impl<L: Language, P: PreviousLookup<L> + ?Sized> PreviousLookup<L> for &P {
    fn lookup(&self, node: L) -> Option<PrevId> {
        (**self).lookup(node)
    }
}

/// Lightweight structural marker for a rebuilt e-graph boundary.
///
/// Across an [`EGraph`]'s lifetime, raw nodes are append-only (`R`) and every
/// effective union reduces `number_of_classes()` (`C`) by 1 (or adds 1
/// explanation-only raw node and 1 union while leaving `C` unchanged), so the
/// cumulative effective-union count is `U = R - C`. Because both `R` and `U`
/// are monotonically non-decreasing, `(R, C)` changes between two rebuilt
/// boundaries iff the e-graph changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Boundary {
    raw_node_count: usize,
    class_count: usize,
}

impl Boundary {
    #[must_use]
    pub(crate) fn of<L: Language, N: Analysis<L>>(egraph: &EGraph<L, N>) -> Self {
        Self {
            raw_node_count: egraph.nodes().len(),
            class_count: egraph.number_of_classes(),
        }
    }
}

/// Recorded at the end of each iteration, after apply and rebuild, so every
/// logged boundary describes a clean e-graph.
impl<L: Language, N: Analysis<L>> IterationData<L, N> for Boundary {
    fn make(runner: &Runner<L, N, Self>) -> Self {
        debug_assert!(runner.egraph.clean, "iteration boundary must be clean");
        Self::of(&runner.egraph)
    }
}

/// Compact partition snapshot (`raw_id -> canonical_owner`) of an earlier
/// rebuilt e-graph boundary (`4 * raw_node_count` bytes, zero capacity slack).
#[derive(Debug)]
pub(crate) struct PrevSnapshot {
    boundary: Boundary,
    owners: Box<[Id]>,
}

impl PrevSnapshot {
    /// Capture the canonical-representative partition of a clean `egraph`.
    pub(crate) fn capture<L: Language, N: Analysis<L>>(egraph: &EGraph<L, N>) -> Self {
        debug_assert!(egraph.clean, "snapshot requires a rebuilt e-graph");
        let boundary = Boundary::of(egraph);
        let owners = (0..boundary.raw_node_count)
            .map(|raw_idx| egraph.find(Id::from(raw_idx)))
            .collect::<Box<[_]>>();
        Self { boundary, owners }
    }

    #[must_use]
    pub(crate) const fn boundary(&self) -> Boundary {
        self.boundary
    }

    #[inline]
    fn find(&self, id: Id) -> Id {
        self.owners[usize::from(id)]
    }

    /// Reconstruct the previous-boundary hashcons index from `curr` without mutating it.
    #[must_use]
    pub(crate) fn prev_index<L: Language, N: Analysis<L>>(
        &self,
        curr: &EGraph<L, N>,
    ) -> PrevIndex<L> {
        PrevIndex::from_snapshot(curr.nodes(), self)
    }
}

/// Two-slot rolling window retaining the latest two distinct rebuilt boundaries.
#[derive(Debug, Default)]
pub(crate) struct RollingSnapshots {
    older: Option<PrevSnapshot>,
    latest: Option<PrevSnapshot>,
}

impl RollingSnapshots {
    #[must_use]
    pub(crate) fn new<L: Language, N: Analysis<L>>(initial: &EGraph<L, N>) -> Self {
        Self {
            older: None,
            latest: Some(PrevSnapshot::capture(initial)),
        }
    }

    /// Advance the window if `egraph`'s boundary differs from `latest`.
    /// Frees `older` before allocating the new `latest` so three snapshots are
    /// never live simultaneously.
    pub(crate) fn observe<L: Language, N: Analysis<L>>(&mut self, egraph: &EGraph<L, N>) {
        let current = Boundary::of(egraph);
        if self
            .latest
            .as_ref()
            .is_some_and(|snap| snap.boundary == current)
        {
            return;
        }
        self.older = None;
        self.older = self.latest.take();
        self.latest = Some(PrevSnapshot::capture(egraph));
    }

    /// Select the last snapshot strictly distinct from `final_boundary`,
    /// immediately dropping the unused slot.
    #[must_use]
    pub(crate) fn into_prev(mut self, final_boundary: Boundary) -> Option<PrevSnapshot> {
        if self
            .latest
            .as_ref()
            .is_some_and(|snap| snap.boundary != final_boundary)
        {
            self.older = None;
            self.latest
        } else {
            self.latest = None;
            self.older.filter(|snap| snap.boundary != final_boundary)
        }
    }
}

/// Canonical-node-to-class lookup reconstructed for one earlier boundary.
///
/// Class ids are snapshot representatives. They are intentionally used only as
/// opaque keys by novelty counting.
#[derive(Debug)]
pub(crate) struct PrevIndex<L> {
    memo: HashMap<L, PrevId>,
}

impl<L: Language> PrevIndex<L> {
    /// Reconstruct an earlier hashcons relation from the final raw-node slice
    /// and a captured [`PrevSnapshot`].
    #[must_use]
    pub(crate) fn from_snapshot(raw_nodes: &[L], snapshot: &PrevSnapshot) -> Self {
        let raw_node_count = snapshot.owners.len();
        assert!(
            raw_node_count <= raw_nodes.len(),
            "previous boundary contains more raw nodes than the final e-graph"
        );

        let mut memo = HashMap::with_capacity_and_hasher(raw_node_count, FixedState::default());
        for (raw_index, raw_node) in raw_nodes[..raw_node_count].iter().enumerate() {
            let mut node = raw_node.clone();
            node.for_each_mut(|child| {
                *child = snapshot.find(*child);
            });
            let owner = snapshot.find(Id::from(raw_index));
            if let Some(previous_owner) = memo.insert(node, PrevId(owner)) {
                assert_eq!(
                    previous_owner.raw(),
                    owner,
                    "congruent old nodes were not joined at the rebuilt boundary"
                );
            }
        }

        Self { memo }
    }
}

impl<L: Language> PreviousLookup<L> for PrevIndex<L> {
    fn lookup(&self, node: L) -> Option<PrevId> {
        self.memo.get(&node).copied()
    }
}

#[cfg(test)]
impl<L: Language, N: Analysis<L>> PreviousLookup<L> for EGraph<L, N> {
    fn lookup(&self, node: L) -> Option<PrevId> {
        EGraph::lookup(self, node).map(|id| PrevId(self.find(id)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::langs::math::{self, Math};

    #[test]
    fn snapshot_reconstructs_merge_and_congruence() {
        let mut graph = EGraph::<Math, ()>::new(());
        let a = graph.add(math::sym("a"));
        let b = graph.add(math::sym("b"));
        let fa = graph.add(Math::Ln(a));
        let fb = graph.add(Math::Ln(b));
        graph.rebuild();
        graph.union(a, b);
        graph.rebuild();

        let snapshot = PrevSnapshot::capture(&graph);
        let index = snapshot.prev_index(&graph);

        assert_eq!(
            index.lookup(Math::Ln(index.lookup(math::sym("a")).unwrap().raw())),
            index.lookup(Math::Ln(index.lookup(math::sym("b")).unwrap().raw()))
        );
        assert_eq!(graph.find(fa), graph.find(fb));
    }

    #[test]
    fn snapshot_boundary_excludes_later_nodes_and_unions() {
        let mut graph = EGraph::<Math, ()>::new(());
        let a = graph.add(math::sym("a"));
        graph.rebuild();
        let snapshot = PrevSnapshot::capture(&graph);

        let b = graph.add(math::sym("b"));
        graph.union(a, b);
        graph.rebuild();

        let index = snapshot.prev_index(&graph);
        assert!(index.lookup(math::sym("a")).is_some());
        assert!(index.lookup(math::sym("b")).is_none());
    }

    #[test]
    fn rolling_snapshots_skip_noop_and_select_distinct_prev() {
        let mut graph = EGraph::<Math, ()>::new(());
        let a = graph.add(math::sym("a"));
        graph.rebuild();
        let b0 = Boundary::of(&graph);
        let mut rolling = RollingSnapshots::new(&graph);

        // No-op observation keeps `older` empty and `latest` at `b0`.
        rolling.observe(&graph);

        let b = graph.add(math::sym("b"));
        graph.union(a, b);
        graph.rebuild();
        let b1 = Boundary::of(&graph);
        rolling.observe(&graph);

        // Trailing no-op (`final_boundary == b1`) selects `older` (`b0`).
        let prev = rolling.into_prev(b1).expect("b0 is distinct from b1");
        assert_eq!(prev.boundary(), b0);
        let index = prev.prev_index(&graph);
        assert!(index.lookup(math::sym("a")).is_some());
        assert!(index.lookup(math::sym("b")).is_none());
    }

    #[test]
    fn snapshot_handles_explanation_hashcons_unions() {
        let mut graph = EGraph::<Math, ()>::new(()).with_explanations_enabled();
        let a = graph.add_uncanonical(math::sym("a"));
        let b = graph.add_uncanonical(math::sym("b"));
        graph.union_trusted(a, b, "merge");
        graph.rebuild();

        let before = Boundary::of(&graph);
        graph.add_uncanonical(Math::Ln(a));
        graph.add_uncanonical(Math::Ln(b));
        graph.rebuild();

        let snap = PrevSnapshot::capture(&graph);
        assert_ne!(snap.boundary(), before);
        let index = snap.prev_index(&graph);
        assert_eq!(
            index.lookup(Math::Ln(index.lookup(math::sym("a")).unwrap().raw())),
            index.lookup(Math::Ln(index.lookup(math::sym("b")).unwrap().raw()))
        );
    }
}
