use std::iter;
use std::time::Duration;

use egg::{
    Analysis, BackoffScheduler, EGraph, Id, Iteration, IterationData, Language, MemoryReport,
    RecExpr, Rewrite, Runner, StopReason,
};
use serde::{Deserialize, Serialize};
use strum::Display;
use thiserror::Error;

use crate::origin::Guide;
use crate::previous::PrevIndex;
use crate::utils::{self, HashMap};

/// Prefix of the machine-readable eqsat progress events written to stderr,
/// to avoid confusion with human-intended logging
pub const EVENT_PREFIX: &str = "@EQSAT";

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
    /// Build a [`Runner`] with these limits, memory tracking, and scheduler.
    #[must_use]
    pub fn build_runner<L: Language, N: Analysis<L> + Default, D: IterationData<L, N>>(
        &self,
    ) -> Runner<L, N, D> {
        let mut runner = Runner::<L, N, D>::new_with_memory_tracker(
            N::default(),
            utils::live_heap_bytes,
            self.max_memory,
        )
        .with_iter_limit(self.max_iters)
        .with_node_limit(self.max_nodes)
        .with_time_limit(Duration::from_secs_f64(self.max_time))
        .with_scheduler(BackoffScheduler::default());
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
}

/// An eqsat run's final e-graph, previous-boundary marker, and metadata.
/// The stored root may become noncanonical after unions.
pub struct EqsatResult<L: Language, N: Analysis<L>> {
    iter_data: Vec<Iteration<Boundary>>,
    prev_boundary: Boundary,
    curr: EGraph<L, N>,
    root: Id,
    stop_reason: StopReason,
    allocated: u64,
    peak_allocated: u64,
}

impl<L: Language, N: Analysis<L>> EqsatResult<L, N> {
    /// Construct a test result with a known previous-boundary marker.
    #[cfg(test)]
    pub(crate) const fn new_for_tests(
        curr: EGraph<L, N>,
        root: Id,
        prev_raw_node_count: usize,
        prev_union_event_count: usize,
    ) -> Self {
        Self {
            iter_data: Vec::new(),
            prev_boundary: Boundary {
                raw_node_count: prev_raw_node_count,
                union_event_count: prev_union_event_count,
            },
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

    /// Consume the result and return the final egraph together with the root id.
    #[must_use]
    pub fn into_curr(self) -> (EGraph<L, N>, Id) {
        (self.curr, self.root)
    }

    /// Consume the result and return the final egraph, root id, and previous boundary.
    pub(crate) fn into_curr_and_boundary(self) -> (EGraph<L, N>, Id, Boundary) {
        (self.curr, self.root, self.prev_boundary)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Boundary {
    raw_node_count: usize,
    union_event_count: usize,
}

impl Boundary {
    fn of<L: Language, N: Analysis<L>>(egraph: &EGraph<L, N>) -> Self {
        Self {
            raw_node_count: egraph.nodes().len(),
            union_event_count: egraph.union_event_count(),
        }
    }

    /// Reconstruct the previous-boundary index from `curr` without mutating it.
    pub(crate) fn prev_index<L: Language, N: Analysis<L>>(
        self,
        curr: &EGraph<L, N>,
    ) -> PrevIndex<L> {
        PrevIndex::from_union_history(
            curr.nodes(),
            self.raw_node_count,
            self.union_event_count,
            curr.union_events(),
        )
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

/// Minimum iterations needed for a meaningful guide/goal split.
const MIN_ITERS: usize = 3;

/// Run eqsat and retain the last distinct boundary before the final e-graph.
/// Returns `None` when too few iterations or distinct states exist.
///
/// # Panics
///
/// Panics if the runner omits its required stop reason.
pub fn run<'a, L, N, R>(
    start: &RecExpr<L>,
    rules: R,
    config: &EqsatConfig,
) -> Option<EqsatResult<L, N>>
where
    L: Language + 'a,
    N: Analysis<L> + Default + 'a,
    R: IntoIterator<Item = &'a Rewrite<L, N>>,
{
    // Analysis hooks may union while the initial expression is inserted, so
    // recording must precede `with_expr`.
    let mut runner = config
        .build_runner()
        .with_union_event_recording()
        .with_expr(start);

    // The pre-search state is never an iteration, so record it by hand. `run`
    // rebuilds before its first iteration; do it here so this boundary is
    // clean and its congruence unions are already in the log.
    runner.egraph.rebuild();
    let initial_boundary = Boundary::of(&runner.egraph);

    runner = runner.run(rules);

    let memory = runner
        .final_memory_report()
        .expect("configured eqsat runner has final memory report");
    let stop_reason = runner.stop_reason.unwrap();
    if config.print_success_iters {
        eprintln!("{EVENT_PREFIX} done stop_reason={stop_reason:?}");
    }

    let root = runner.roots[0];
    let iter_data = runner.iterations;
    let curr = runner.egraph;

    if iter_data.len() < MIN_ITERS {
        return None;
    }

    // Every iteration rebuilds before recording its data, so the last logged
    // boundary already describes the final e-graph.
    debug_assert!(curr.clean, "a finished run leaves a clean e-graph");
    let final_boundary = Boundary::of(&curr);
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
    Some(EqsatResult {
        iter_data,
        prev_boundary,
        curr,
        root,
        stop_reason,
        allocated: memory.final_reading,
        peak_allocated: memory.peak_reading,
    })
}

/// Whether the canonical root reaches `goal`.
fn goal_reached<L: Language, N: Analysis<L>>(
    goal: &RecExpr<L>,
    egraph: &EGraph<L, N>,
    root: Id,
) -> bool {
    let root = egraph.find(root);
    egraph
        .lookup_expr(goal)
        .is_some_and(|e| egraph.find(e) == root)
}

/// Run `runner` under `catch_unwind`, returning the finished runner and its
/// final memory report, or `None` if `runner.run` panicked.
///
/// # Panics
///
/// Panics if `runner` was not configured with a memory tracker.
pub fn run_catching_panic<L: Language, N: Analysis<L>, D: IterationData<L, N>>(
    runner: Runner<L, N, D>,
    rules: &[Rewrite<L, N>],
) -> Option<(Runner<L, N, D>, MemoryReport)> {
    let runner =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner.run(rules))).ok()?;
    let memory = runner
        .final_memory_report()
        .expect("configured runner has final memory report");
    Some((runner, memory))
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
    guides: &[Guide<L>],
    goal: &RecExpr<L>,
    rules: &[Rewrite<L, N>],
    eqsat: &EqsatConfig,
    full_union: bool,
) -> Result<RunStats, AttemptError> {
    assert!(!guides.is_empty(), "must have at least one guide");

    let runner = eqsat.build_runner();
    let mut runner = if full_union {
        add_with_full_union(runner, guides)
    } else {
        add_with_root_union(runner, guides)
    };

    runner.egraph.rebuild();

    run_until_goal(runner, goal, rules, format_args!("guides: {guides:?}"))
}

/// Run single-seed eqsat until `goal` is reached or a limit stops the run.
#[expect(clippy::missing_errors_doc)]
pub fn unguided<L: Language + 'static, N: Analysis<L> + Default>(
    start: &RecExpr<L>,
    goal: &RecExpr<L>,
    rules: &[Rewrite<L, N>],
    eqsat: &EqsatConfig,
) -> Result<RunStats, AttemptError> {
    let runner = eqsat.build_runner().with_expr(start);
    run_until_goal(runner, goal, rules, format_args!("start term: {start:?}"))
}

/// Run `rules` on a prepared `runner` until `goal` is reached or a limit stops
/// the run, then report the final e-graph.
fn run_until_goal<L: Language + 'static, N: Analysis<L> + Default>(
    mut runner: Runner<L, N, ()>,
    goal: &RecExpr<L>,
    rules: &[Rewrite<L, N>],
    context: std::fmt::Arguments,
) -> Result<RunStats, AttemptError> {
    let goal_clone = goal.clone();
    runner.hooks.insert(
        0,
        Box::new(move |r: &mut Runner<L, N, ()>| {
            let root = r.roots[0];
            if goal_reached(&goal_clone, &r.egraph, root) {
                return Err("goal found".to_owned());
            }
            Ok(())
        }),
    );

    let Some((mut runner, memory)) = run_catching_panic(runner, rules) else {
        eprintln!("Panic caught during verification for {context}");
        return Err(AttemptError::PanicWhileAttempt);
    };
    runner.egraph.rebuild();
    let root = runner.roots[0];
    let reached = goal_reached(goal, &runner.egraph, root);
    let stop_reason = runner.stop_reason;
    let stats = RunStats {
        iterations: runner.iterations,
        nodes: runner.egraph.total_number_of_nodes(),
        classes: runner.egraph.classes().len(),
        allocated: memory.final_reading,
        peak_allocated: memory.peak_reading,
    };
    if reached {
        Ok(stats)
    } else {
        Err(AttemptError::Unreached {
            stop_reason: stop_reason.unwrap(),
            stats,
        })
    }
}

fn add_with_root_union<L: Language, N: Analysis<L>, D: IterationData<L, N>>(
    mut runner: Runner<L, N, D>,
    guides: &[Guide<L>],
) -> Runner<L, N, D> {
    for guide in guides {
        runner = runner.with_expr(guide.expr());
    }

    // Union all guide roots together before running
    for &root in &runner.roots[1..] {
        runner.egraph.union(runner.roots[0], root);
    }
    runner
}

fn add_with_full_union<L: Language, N: Analysis<L>, D: IterationData<L, N>>(
    mut runner: Runner<L, N, D>,
    guides: &[Guide<L>],
) -> Runner<L, N, D> {
    let mut origin_to_new_ids: HashMap<Id, Vec<Id>> = HashMap::default();

    for guide in guides {
        let new_root = add_uncanon_remember(&mut runner.egraph, guide, &mut origin_to_new_ids);
        runner.roots.push(new_root);
    }

    // Union all nodes that shared an eclass in the original egraph
    for new_ids in origin_to_new_ids.values() {
        if let Some((&first, rest)) = new_ids.split_first() {
            for &id in rest {
                runner.egraph.union(first, id);
            }
        }
    }
    runner
}

fn add_uncanon_remember<L: Language, N: Analysis<L>>(
    graph: &mut EGraph<L, N>,
    guide: &Guide<L>,
    origin_to_new_ids: &mut HashMap<Id, Vec<Id>>,
) -> Id {
    let nodes = guide.expr().as_ref();
    let mut remap = Vec::with_capacity(nodes.len());
    for (node, &origin) in nodes.iter().zip(guide.origins()) {
        let mapped = node.clone().map_children(|c| remap[usize::from(c)]);
        let new_id = graph.add_uncanonical(mapped);
        remap.push(new_id);
        origin_to_new_ids.entry(origin).or_default().push(new_id);
    }
    *remap.last().expect("guide expression is non-empty")
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::langs::math::{self, ConstantFold, Math};
    use crate::previous::PreviousLookup;

    // jemalloc stats are process-wide, so keep allocation-sensitive tests from
    // perturbing one another.
    static HEAP_TEST_LOCK: Mutex<()> = Mutex::new(());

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

        let result = run::<Math, (), _>(&start, rules.iter(), &config)
            .expect("three boundary states should produce a previous index");
        let union_event_count = result.curr().union_event_count();
        let prev = result.prev_boundary.prev_index(&result.curr);
        assert_eq!(
            result.curr().union_event_count(),
            union_event_count,
            "reconstructing the previous index must not drain the final e-graph"
        );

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

        let prev_again = result.prev_boundary.prev_index(&result.curr);
        assert!(prev_again.lookup(math::sym("a")).is_some());
        assert!(prev_again.lookup(math::sym("c")).is_none());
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

        assert!(guided::<Math, ()>(&[g1.clone(), g2.clone()], &goal, &[], &config, true).is_ok());
        assert!(guided::<Math, ()>(&[g1, g2], &goal, &[], &config, false).is_err());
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

        let result = guided::<Math, ConstantFold>(&[guide], &goal, &math::rules(), &config, false);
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

        let result = unguided::<Math, ConstantFold>(&seed, &goal, &math::rules(), &config);
        assert!(
            result.is_ok(),
            "(+ x 0) and x share the root e-class even after x becomes its representative"
        );
    }

    /// Readings include heap allocated before the runner.
    #[test]
    fn readings_include_heap_held_before_the_runner_existed() {
        const BYTES: usize = 32 * 1024 * 1024;
        const PAGE_SIZE: usize = 4096;
        let _guard = HEAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let mut held = vec![0_u8; BYTES];
        for byte in held.iter_mut().step_by(PAGE_SIZE) {
            *byte = 1;
        }
        let runner = Runner::<Math, ConstantFold>::new_with_memory_tracker(
            ConstantFold,
            utils::live_heap_bytes,
            None,
        );
        std::hint::black_box(&held);
        let reading = runner.sample_memory().unwrap();

        assert!(
            reading >= BYTES as u64,
            "pre-existing heap was excluded from the absolute reading: {reading}"
        );
    }

    #[test]
    fn runner_and_with_expr_allocations_are_measured() {
        let _guard = HEAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut expr = RecExpr::<Math>::default();
        let mut root = expr.add(Math::Symbol("x".into()));
        for _ in 0..50_000 {
            root = expr.add(Math::Sin(root));
        }
        std::hint::black_box(root);

        let before = utils::live_heap_bytes();
        let config = EqsatConfig {
            max_iters: 1,
            max_nodes: usize::MAX,
            max_time: 60.0,
            max_memory: None,
            print_success_iters: false,
        };
        let runner = config
            .build_runner::<_, ConstantFold, ()>()
            .with_expr(&expr);
        std::hint::black_box(&runner);

        let reading = runner.sample_memory().unwrap();
        assert!(
            reading.saturating_sub(before) > 1024 * 1024,
            "Runner construction and with_expr allocation were not measured: \
             {before} -> {reading}"
        );
    }

    /// `utils::live_heap_bytes` tracks allocation and release under jemalloc.
    #[test]
    fn live_heap_tracks_allocations() {
        const BYTES: usize = 512 * 1024 * 1024; // 512 MiB
        const PAGE_SIZE: usize = 4096;
        let _guard = HEAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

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
