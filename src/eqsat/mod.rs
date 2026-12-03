mod memory;
mod runner;

use std::cell::RefCell;
use std::iter;
use std::rc::Rc;
use std::time::Duration;

use egg::{Analysis, EGraph, Id, Iteration, IterationData, Language, RecExpr, Rewrite, Runner};
use serde::{Deserialize, Serialize};
use strum::Display;
use thiserror::Error;

use crate::eqsat::runner::TrackedRunner;
use crate::origin::Guide;
use crate::previous::{PrevIndex, PrevSnapshot, RollingSnapshots};

use memory::MemoryReport;

pub use crate::previous::Boundary;

/// Prefix of the machine-readable eqsat progress events written to stderr,
/// to avoid confusion with human-intended logging
pub const EVENT_PREFIX: &str = "@EQSAT";

/// Reason an eqsat [`TrackedRunner`] stopped, extending [`egg::StopReason`] with
/// [`StopReason::MemoryLimit`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum StopReason {
    Saturated,
    IterationLimit(usize),
    NodeLimit(usize),
    TimeLimit(f64),
    MemoryLimit(u64),
    Other(String),
}

/// Completed eqsat run output with translated [`StopReason`] and [`MemoryReport`].
pub struct FinishedRun<L: Language, N: Analysis<L>, D = ()> {
    pub runner: Runner<L, N, D>,
    pub stop_reason: StopReason,
    pub memory: MemoryReport,
}

/// Measurements collected from a finished eqsat run after rebuilding.
#[derive(Debug, Clone, Serialize)]
pub struct RunStats {
    pub iterations: Vec<Iteration<()>>,
    pub nodes: usize,
    pub classes: usize,
    /// Final process live heap.
    pub allocated: u64,
    /// Peak process live heap.
    pub peak_allocated: u64,
}

#[derive(Debug, Error, Display, Serialize, Clone)]
pub enum AttemptError {
    Unreached {
        stop_reason: StopReason,
        #[serde(flatten)]
        stats: RunStats,
    },
    PanicWhileAttempt,
}

/// Eqsat limits and shared `--max-*` CLI arguments.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, clap::Args)]
pub struct EqsatConfig {
    /// Maximum eqsat iterations.
    #[arg(long, default_value_t = 10_000)]
    pub max_iters: usize,

    /// Maximum eqsat egraph nodes.
    #[arg(long, default_value_t = 10_000_000)]
    pub max_nodes: usize,

    /// Maximum eqsat wall-clock seconds.
    #[arg(long, default_value_t = 300.0)]
    pub max_time: f64,

    /// Process live-heap ceiling in bytes, or unbounded when unset.
    #[arg(long)]
    pub max_memory: Option<u64>,

    /// Print machine-readable progress events to stderr: `@EQSAT iter=N` once
    /// N iterations have completed and the N-th applied a rewrite, then
    /// `@EQSAT done ...`.
    #[arg(long, default_value_t = false)]
    pub print_success_iters: bool,
}

impl EqsatConfig {
    /// Build a [`TrackedRunner`] with these limits, memory tracking, and scheduler.
    #[must_use]
    fn build_runner<L: Language, N: Analysis<L> + Default, D: IterationData<L, N>>(
        &self,
    ) -> TrackedRunner<L, N, D> {
        let mut runner = TrackedRunner::<L, N, D>::new(N::default(), self.max_memory)
            .with_iter_limit(self.max_iters)
            .with_node_limit(self.max_nodes)
            .with_time_limit(Duration::from_secs_f64(self.max_time));
        if self.print_success_iters {
            runner = runner.with_hook(|r| {
                // Hooks run before iteration `iterations.len()`, so the value
                // is the count of iterations that completed.
                // Only print after an iteration that applied a rewrite.
                // This skips iterations with all rules banned.
                if let Some(last_iter) = r.iterations.last()
                    && !last_iter.applied.is_empty()
                {
                    eprintln!("{EVENT_PREFIX} iter={}", r.iterations.len());
                }
                Ok(())
            });
        }
        runner
    }

    /// Minimum iterations needed for a meaningful guide/goal split.
    const MIN_ITERS: usize = 3;

    /// Run eqsat and, when `track_prev` is `true`, retain a compact snapshot of the
    /// last distinct boundary before the final e-graph.
    /// Returns `None` when too few iterations or distinct states exist.
    ///
    /// # Panics
    ///
    /// Panics if internal hook or snapshot invariants are violated.
    pub fn run<'a, L, N, R>(
        &self,
        start: &RecExpr<L>,
        rules: R,
        track_prev: bool,
    ) -> Option<EqsatResult<L, N>>
    where
        L: Language + 'a,
        N: Analysis<L> + Default + 'a,
        R: IntoIterator<Item = &'a Rewrite<L, N>>,
    {
        let mut tracked = self.build_runner::<L, N, Boundary>().with_expr(start);

        // The pre-search state is never an iteration, so rebuild before `run` to
        // settle initial congruence unions before capturing the initial boundary.
        tracked.runner.egraph.rebuild();
        let initial_boundary = Boundary::of(&tracked.runner.egraph);

        let rolling = if track_prev {
            let state = Rc::new(RefCell::new(RollingSnapshots::new(&tracked.runner.egraph)));
            let hook_state = Rc::clone(&state);
            tracked = tracked.with_hook(move |r| {
                debug_assert!(r.egraph.clean, "hook boundary must be clean");
                hook_state.borrow_mut().observe(&r.egraph);
                Ok(())
            });
            Some(state)
        } else {
            None
        };

        let finished = tracked.run(rules);
        let memory = finished.memory;
        let stop_reason = finished.stop_reason;
        if self.print_success_iters {
            eprintln!("{EVENT_PREFIX} done stop_reason={stop_reason:?}");
        }

        let root = finished.runner.roots[0];
        let iter_data = finished.runner.iterations;
        let curr = finished.runner.egraph;

        debug_assert!(curr.clean, "a finished run leaves a clean e-graph");
        let final_boundary = Boundary::of(&curr);

        // Drop the unused rolling slot immediately so at most one boundary snapshot
        // stays live after `run`.
        let prev_snapshot = rolling.and_then(|rc| {
            Rc::into_inner(rc)
                .expect("TrackedRunner::run cleared runner hooks")
                .into_inner()
                .into_prev(final_boundary)
        });

        if iter_data.len() < Self::MIN_ITERS {
            return None;
        }

        debug_assert_eq!(
            iter_data.last().map(|i| i.data),
            Some(final_boundary),
            "last logged boundary must match the final e-graph"
        );

        let Some(prev_boundary) = iter::once(initial_boundary)
            .chain(iter_data.iter().map(|i| i.data))
            .rev()
            .find(|b| *b != final_boundary)
        else {
            eprintln!("Egraph never produced a distinct earlier state");
            return None;
        };

        if track_prev {
            let snap = prev_snapshot
                .as_ref()
                .expect("rolling snapshot must exist whenever a distinct earlier boundary exists");
            debug_assert_eq!(snap.boundary(), prev_boundary);
        }

        Some(EqsatResult {
            iter_data,
            prev_snapshot,
            curr,
            root,
            stop_reason,
            allocated: memory.final_reading,
            peak_allocated: memory.peak_reading,
        })
    }

    /// Run eqsat from unioned `guides` and check whether `goal` is reached.
    /// Returns [`RunStats`] if reached, an error otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`AttemptError`] if the goal is unreached or the run panics.
    ///
    /// # Panics
    ///
    /// Panics if `guides` is empty.
    pub fn guided<L: Language + 'static, N: Analysis<L> + Default>(
        &self,
        guides: &[Guide<L>],
        goal: RecExpr<L>,
        rules: &[Rewrite<L, N>],
        full_union: bool,
    ) -> Result<RunStats, AttemptError> {
        assert!(!guides.is_empty(), "must have at least one guide");

        let runner = self.build_runner();
        let mut runner = if full_union {
            runner.with_guides_full_union(guides)
        } else {
            runner.with_guides_root_union(guides)
        };

        runner.runner.egraph.rebuild();

        runner.run_until_goal(goal, rules, format_args!("guides: {guides:?}"))
    }

    /// Run `rules` from `start` until a limit stops the run or the e-graph saturates.
    /// Returns `None` if the run panicked.
    #[must_use]
    pub fn run_from<L: Language, N: Analysis<L> + Default>(
        &self,
        start: &RecExpr<L>,
        rules: &[Rewrite<L, N>],
    ) -> Option<FinishedRun<L, N, ()>> {
        self.runner_from(start).run_catching_panic(rules)
    }

    /// Build a [`TrackedRunner`] seeded with `start`.
    fn runner_from<L: Language, N: Analysis<L> + Default>(
        &self,
        start: &RecExpr<L>,
    ) -> TrackedRunner<L, N, ()> {
        self.build_runner().with_expr(start)
    }

    /// Run single-seed eqsat until `goal` is reached or a limit stops the run.
    #[expect(clippy::missing_errors_doc)]
    pub fn unguided<L: Language + 'static, N: Analysis<L> + Default>(
        &self,
        start: &RecExpr<L>,
        goal: RecExpr<L>,
        rules: &[Rewrite<L, N>],
    ) -> Result<RunStats, AttemptError> {
        self.runner_from(start)
            .run_until_goal(goal, rules, format_args!("start term: {start:?}"))
    }
}

/// An eqsat run's final e-graph, optional previous-boundary snapshot, and metadata.
/// The stored root may become noncanonical after unions.
pub struct EqsatResult<L: Language, N: Analysis<L>> {
    iter_data: Vec<Iteration<Boundary>>,
    prev_snapshot: Option<PrevSnapshot>,
    curr: EGraph<L, N>,
    root: Id,
    stop_reason: StopReason,
    allocated: u64,
    peak_allocated: u64,
}

impl<L: Language, N: Analysis<L>> EqsatResult<L, N> {
    /// Construct a test result with a captured previous-boundary snapshot.
    #[cfg(test)]
    pub(crate) const fn new_for_tests(
        curr: EGraph<L, N>,
        root: Id,
        prev_snapshot: PrevSnapshot,
    ) -> Self {
        Self {
            iter_data: Vec::new(),
            prev_snapshot: Some(prev_snapshot),
            curr,
            root,
            stop_reason: StopReason::Saturated,
            allocated: 0,
            peak_allocated: 0,
        }
    }

    #[must_use]
    pub const fn curr(&self) -> &EGraph<L, N> {
        &self.curr
    }

    pub(crate) const fn root(&self) -> Id {
        self.root
    }

    /// Reconstruct the previous-boundary lookup index from `curr` without mutating it.
    ///
    /// # Panics
    ///
    /// Panics if [`run`] was invoked with `track_prev = false`.
    pub(crate) fn prev_index(&self) -> PrevIndex<L> {
        self.prev_snapshot
            .as_ref()
            .expect("EqsatResult built without track_prev cannot reconstruct PrevIndex")
            .prev_index(&self.curr)
    }

    /// Per-iteration metadata, starting with the initial e-graph iteration.
    #[must_use]
    pub const fn iterations(&self) -> &[Iteration<Boundary>] {
        self.iter_data.as_slice()
    }

    #[must_use]
    pub const fn stop_reason(&self) -> &StopReason {
        &self.stop_reason
    }

    /// Final process live heap while the final e-graph was alive.
    #[must_use]
    pub const fn allocated(&self) -> u64 {
        self.allocated
    }

    /// Peak process live heap during the run.
    #[must_use]
    pub const fn peak_allocated(&self) -> u64 {
        self.peak_allocated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::langs::math::{self, ConstantFold, Math};
    use crate::previous::PreviousLookup;
    use crate::utils;

    #[test]
    fn run_reconstructs_the_boundary_before_trailing_noop() {
        let start: RecExpr<Math> = "a".parse().unwrap();
        let rules = [
            egg::rewrite!("a-to-b"; "a" => "b"),
            egg::rewrite!("b-to-c"; "b" => "c"),
        ];
        let config = EqsatConfig {
            max_iters: 10,
            max_nodes: 100,
            max_time: 60.0,
            max_memory: None,
            print_success_iters: false,
        };

        let result = config
            .run::<Math, (), _>(&start, rules.iter(), true)
            .expect("three boundary states should produce a previous index");
        let prev = result.prev_index();

        let a = prev
            .lookup(math::sym("a"))
            .expect("a existed at the boundary");
        let b = prev
            .lookup(math::sym("b"))
            .expect("b existed at the boundary");
        assert_eq!(a, b, "a and b were already unioned at the boundary");
        assert!(
            prev.lookup(math::sym("c")).is_none(),
            "c was added only in the final distinct state"
        );

        let prev_again = result.prev_index();
        assert!(prev_again.lookup(math::sym("a")).is_some());
        assert!(prev_again.lookup(math::sym("c")).is_none());
    }

    #[test]
    fn run_reconstructs_boundary_when_stopped_at_iter_limit() {
        let start: RecExpr<Math> = "a".parse().unwrap();
        let rules = [
            egg::rewrite!("a-to-b"; "a" => "b"),
            egg::rewrite!("b-to-c"; "b" => "c"),
            egg::rewrite!("c-to-d"; "c" => "d"),
        ];
        let config = EqsatConfig {
            max_iters: 3,
            max_nodes: 100,
            max_time: 60.0,
            max_memory: None,
            print_success_iters: false,
        };

        let result = config
            .run::<Math, (), _>(&start, rules.iter(), true)
            .expect("three growing iterations should produce a previous index");
        assert_eq!(result.stop_reason(), &StopReason::IterationLimit(3));
        let prev = result.prev_index();

        let a = prev.lookup(math::sym("a")).unwrap();
        let c = prev.lookup(math::sym("c")).expect("iter 1 already added c");
        assert_eq!(a, c);
        assert!(
            prev.lookup(math::sym("d")).is_none(),
            "d was only added in the final iteration"
        );
    }

    #[test]
    fn guided_full_union_merges_shared_subterm_origins() {
        // Two guides `(+ a c)` and `(+ b d)` whose left children share origin 1,
        // right children share origin 2, and roots share origin 3.
        // With no rewrite rules, `(+ a d)` is reachable iff internal origins are unioned.
        let g1 = Guide::new(
            "(+ a c)".parse::<RecExpr<Math>>().unwrap(),
            vec![Id::from(1), Id::from(2), Id::from(3)],
        );
        let g2 = Guide::new(
            "(+ b d)".parse::<RecExpr<Math>>().unwrap(),
            vec![Id::from(1), Id::from(2), Id::from(3)],
        );
        let goal: RecExpr<Math> = "(+ a d)".parse().unwrap();
        let config = EqsatConfig {
            max_iters: 5,
            max_nodes: 1000,
            max_time: 60.0,
            max_memory: None,
            print_success_iters: false,
        };

        assert!(
            config
                .guided::<Math, ()>(&[g1.clone(), g2.clone()], goal.clone(), &[], true)
                .is_ok()
        );
        assert!(
            config
                .guided::<Math, ()>(&[g1, g2], goal, &[], false)
                .is_err()
        );
    }

    #[test]
    fn verify_reachability_enforces_memory_limit() {
        let guide = Guide::new("x".parse().unwrap(), vec![Id::from(0)]);
        let goal = "definitely_unreachable".parse().unwrap();
        let config = EqsatConfig {
            max_iters: 100,
            max_nodes: usize::MAX,
            max_time: 60.0,
            max_memory: Some(0),
            print_success_iters: false,
        };

        let result = config.guided::<Math, ConstantFold>(&[guide], goal, &math::rules(), false);
        assert!(matches!(
            result,
            Err(AttemptError::Unreached {
                stop_reason: StopReason::MemoryLimit(observed),
                ..
            }) if observed > 0
        ));
    }

    #[test]
    fn unguided_reachability_canonicalizes_a_stale_root() {
        let seed = "(+ x 0)".parse().unwrap();
        let goal = "x".parse().unwrap();
        let config = EqsatConfig {
            max_iters: 10,
            max_nodes: 10_000,
            max_time: 60.0,
            max_memory: None,
            print_success_iters: false,
        };

        let result = config.unguided::<Math, ConstantFold>(&seed, goal, &math::rules());
        assert!(
            result.is_ok(),
            "(+ x 0) and x share the root e-class even after x becomes its representative"
        );
    }

    /// `utils::live_heap_bytes` tracks allocation and release under jemalloc.
    #[test]
    fn live_heap_tracks_allocations() {
        const BYTES: usize = 512 * 1024 * 1024; // 512 MiB
        const PAGE_SIZE: usize = 4096;

        let before = utils::live_heap_bytes();

        // Touch every page so the allocation is real, then drop it.
        let mut buf = vec![0u8; BYTES];
        for i in (0..BYTES).step_by(PAGE_SIZE) {
            buf[i] = 1;
        }
        std::hint::black_box(&buf);
        let peak = utils::live_heap_bytes();
        drop(buf);

        let after = utils::live_heap_bytes();

        // The buffer clearly showed up in the live-heap reading...
        assert!(
            peak >= before + BYTES as u64 / 2,
            "live heap did not grow with the buffer: before {before}, peak {peak}"
        );
        // ...and dropping it released most of it (allow slack for other allocs).
        assert!(
            after < peak - BYTES as u64 / 2,
            "live heap did not drop after free: peak {peak}, after {after}"
        );
    }
}
