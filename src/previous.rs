//! Compact rolling boundary snapshots for an earlier e-graph state.

use egg::{Analysis, EGraph, Id, IterationData, Language, Runner};
use serde::Serialize;

/// Opaque canonical class identifier from the previous e-graph boundary.
///
/// Distinct from current-graph [`Id`]s so current and previous classes cannot
/// be swapped or used to index the wrong e-graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PrevId(Id);

impl PrevId {
    /// Underlying representative id in the shared raw-node namespace.
    ///
    /// Because classes are only unioned between `prev` and `curr`,
    /// `curr.find(pc.raw())` gives the unique current class containing `pc`.
    #[must_use]
    pub(crate) const fn raw(self) -> Id {
        self.0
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

    /// Number of raw nodes present at the captured boundary.
    #[must_use]
    pub(crate) const fn raw_node_count(&self) -> usize {
        self.owners.len()
    }

    /// Canonical `prev` class owning raw node `id` (`usize::from(id) < raw_node_count()`).
    #[inline]
    #[must_use]
    pub(crate) fn find(&self, id: Id) -> PrevId {
        PrevId(self.owners[usize::from(id)])
    }

    /// Test-only linear lookup of a canonical `prev` e-node in `curr.nodes()[..raw_node_count()]`.
    #[cfg(test)]
    pub(crate) fn lookup_in<L: Language, N: Analysis<L>>(
        &self,
        curr: &EGraph<L, N>,
        target: &L,
    ) -> Option<PrevId> {
        let raw_nodes = curr.nodes();
        assert!(self.raw_node_count() <= raw_nodes.len());
        for (raw_idx, raw_node) in raw_nodes[..self.raw_node_count()].iter().enumerate() {
            let mut canonical = raw_node.clone();
            canonical.for_each_mut(|child| {
                *child = self.find(*child).raw();
            });
            if &canonical == target {
                return Some(self.find(Id::from(raw_idx)));
            }
        }
        None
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

        assert_eq!(
            snapshot.lookup_in(
                &graph,
                &Math::Ln(snapshot.lookup_in(&graph, &math::sym("a")).unwrap().raw())
            ),
            snapshot.lookup_in(
                &graph,
                &Math::Ln(snapshot.lookup_in(&graph, &math::sym("b")).unwrap().raw())
            )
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

        assert!(snapshot.lookup_in(&graph, &math::sym("a")).is_some());
        assert!(snapshot.lookup_in(&graph, &math::sym("b")).is_none());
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
        assert!(prev.lookup_in(&graph, &math::sym("a")).is_some());
        assert!(prev.lookup_in(&graph, &math::sym("b")).is_none());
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
        assert_eq!(
            snap.lookup_in(
                &graph,
                &Math::Ln(snap.lookup_in(&graph, &math::sym("a")).unwrap().raw())
            ),
            snap.lookup_in(
                &graph,
                &Math::Ln(snap.lookup_in(&graph, &math::sym("b")).unwrap().raw())
            )
        );
    }
}
