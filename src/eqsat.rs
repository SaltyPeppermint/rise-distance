use std::cell::{Cell, RefCell};
use std::iter;
use std::rc::Rc;
use std::time::Duration;

use egg::{
    Analysis, BackoffScheduler, EGraph, Id, Iteration, IterationData, Language, RecExpr, Rewrite,
    RewriteScheduler, Runner, RunnerLimits, SearchMatches,
};
use serde::{Deserialize, Serialize};
use strum::Display;
use thiserror::Error;

use crate::origin::Guide;
use crate::previous::{PrevIndex, PrevSnapshot, RollingSnapshots};
use crate::utils::{self, HashMap};

pub use crate::previous::Boundary;

/// Prefix of the machine-readable eqsat progress events written to stderr,
/// to avoid confusion with human-intended logging
pub const EVENT_PREFIX: &str = "@EQSAT";

const MEMORY_LIMIT_SENTINEL: &str = "__rise_memory_limit__";
const DEFERRED_MEMORY_SENTINEL: &str = "__rise_deferred_memory_limit__";

/// A function that samples the process's current live heap in bytes.
pub type MemorySampler = fn() -> u64;

/// Final memory accounting for a completed [`TrackedRunner`] run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MemoryReport {
    /// Fresh sample taken at the end of [`TrackedRunner::run`].
    pub final_reading: u64,
    /// Largest process live-heap reading sampled during the run.
    pub peak_reading: u64,
    /// Configured absolute process live-heap ceiling.
    pub absolute_limit: Option<u64>,
}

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

struct MemoryState {
    sampler: MemorySampler,
    absolute_limit: Option<u64>,
    latest: Cell<u64>,
    peak_reading: Cell<u64>,
    tripped_reading: Cell<Option<u64>>,
    deferred_from_apply: Cell<bool>,
}

impl MemoryState {
    fn new(sampler: MemorySampler, absolute_limit: Option<u64>) -> Self {
        let initial = sampler();
        Self {
            sampler,
            absolute_limit,
            latest: Cell::new(initial),
            peak_reading: Cell::new(initial),
            tripped_reading: Cell::new(None),
            deferred_from_apply: Cell::new(false),
        }
    }

    fn sample(&self) -> u64 {
        let reading = (self.sampler)();
        self.latest.set(reading);
        self.peak_reading.set(self.peak_reading.get().max(reading));
        reading
    }

    fn check_reading(&self, reading: u64) -> Option<u64> {
        if self.absolute_limit.is_some_and(|limit| reading >= limit) {
            if self.tripped_reading.get().is_none() {
                self.tripped_reading.set(Some(reading));
            }
            Some(self.tripped_reading.get().unwrap_or(reading))
        } else {
            None
        }
    }
}

/// Wraps [`BackoffScheduler`] to sample process live heap after every rule's
/// search and application without patching `egg`.
struct MemoryScheduler {
    inner: BackoffScheduler,
    memory: Rc<MemoryState>,
}

impl<L: Language, N: Analysis<L>> RewriteScheduler<L, N> for MemoryScheduler {
    fn can_stop(&mut self, iteration: usize) -> bool {
        !self.memory.deferred_from_apply.get()
            && <BackoffScheduler as RewriteScheduler<L, N>>::can_stop(&mut self.inner, iteration)
    }

    fn search_rewrite<'a>(
        &mut self,
        iteration: usize,
        egraph: &EGraph<L, N>,
        rewrite: &'a Rewrite<L, N>,
    ) -> Vec<SearchMatches<'a, L>> {
        <BackoffScheduler as RewriteScheduler<L, N>>::search_rewrite(
            &mut self.inner,
            iteration,
            egraph,
            rewrite,
        )
    }

    fn search_rewrites<'a>(
        &mut self,
        iteration: usize,
        egraph: &EGraph<L, N>,
        rewrites: &[&'a Rewrite<L, N>],
        limits: &RunnerLimits,
    ) -> egg::RunnerResult<Vec<Vec<SearchMatches<'a, L>>>> {
        let mut matches = Vec::new();
        for rw in rewrites {
            let ms =
                <Self as RewriteScheduler<L, N>>::search_rewrite(self, iteration, egraph, rw);
            matches.push(ms);
            limits.check_limits(iteration, egraph)?;
            let reading = self.memory.sample();
            if self.memory.check_reading(reading).is_some() {
                return Err(egg::StopReason::Other(MEMORY_LIMIT_SENTINEL.to_owned()));
            }
        }
        Ok(matches)
    }

    fn apply_rewrite(
        &mut self,
        iteration: usize,
        egraph: &mut EGraph<L, N>,
        rewrite: &Rewrite<L, N>,
        matches: Vec<SearchMatches<L>>,
    ) -> usize {
        if self.memory.deferred_from_apply.get() {
            return 0;
        }
        let applied = <BackoffScheduler as RewriteScheduler<L, N>>::apply_rewrite(
            &mut self.inner,
            iteration,
            egraph,
            rewrite,
            matches,
        );
        let reading = self.memory.sample();
        if self.memory.check_reading(reading).is_some() {
            self.memory.deferred_from_apply.set(true);
        }
        applied
    }
}

/// Completed [`TrackedRunner`] output with translated [`StopReason`] and [`MemoryReport`].
pub struct FinishedRun<L: Language, N: Analysis<L>, D = ()> {
    pub runner: Runner<L, N, D>,
    pub stop_reason: StopReason,
    pub memory: MemoryReport,
}

/// [`Runner`] paired with hook- and scheduler-driven live-heap tracking.
pub struct TrackedRunner<L: Language, N: Analysis<L>, D = ()> {
    pub runner: Runner<L, N, D>,
    memory: Rc<MemoryState>,
}

impl<L: Language, N: Analysis<L>, D: IterationData<L, N>> TrackedRunner<L, N, D> {
    /// Create a memory-tracked [`Runner`] with [`BackoffScheduler`] and `Hook 0`
    /// enforcing `absolute_limit` at iteration start.
    #[must_use]
    pub fn new(analysis: N, sampler: MemorySampler, absolute_limit: Option<u64>) -> Self {
        let memory = Rc::new(MemoryState::new(sampler, absolute_limit));
        let scheduler = MemoryScheduler {
            inner: BackoffScheduler::default(),
            memory: Rc::clone(&memory),
        };
        let hook_memory = Rc::clone(&memory);
        let runner = Runner::<L, N, D>::new(analysis)
            .with_scheduler(scheduler)
            .with_hook(move |_| {
                if hook_memory.deferred_from_apply.get() {
                    return Err(DEFERRED_MEMORY_SENTINEL.to_owned());
                }
                let reading = hook_memory.sample();
                if hook_memory.check_reading(reading).is_some() {
                    return Err(MEMORY_LIMIT_SENTINEL.to_owned());
                }
                Ok(())
            });
        Self { runner, memory }
    }

    #[must_use]
    pub fn with_iter_limit(mut self, iter_limit: usize) -> Self {
        self.runner = self.runner.with_iter_limit(iter_limit);
        self
    }

    #[must_use]
    pub fn with_node_limit(mut self, node_limit: usize) -> Self {
        self.runner = self.runner.with_node_limit(node_limit);
        self
    }

    #[must_use]
    pub fn with_time_limit(mut self, time_limit: Duration) -> Self {
        self.runner = self.runner.with_time_limit(time_limit);
        self
    }

    #[must_use]
    pub fn with_expr(mut self, expr: &RecExpr<L>) -> Self {
        self.runner = self.runner.with_expr(expr);
        self
    }

    #[must_use]
    pub fn with_hook<F>(mut self, hook: F) -> Self
    where
        F: FnMut(&mut Runner<L, N, D>) -> Result<(), String> + 'static,
    {
        self.runner = self.runner.with_hook(hook);
        self
    }

    /// Take, store, and return a fresh absolute process-memory sample.
    #[must_use]
    pub fn sample_memory(&self) -> u64 {
        self.memory.sample()
    }

    /// Run `rules` to termination, release all hook closures, finalize memory,
    /// and translate [`egg::StopReason`].
    ///
    /// # Panics
    ///
    /// Panics if the underlying `egg` runner omits its stop reason.
    #[must_use]
    pub fn run<'a, R>(self, rules: R) -> FinishedRun<L, N, D>
    where
        R: IntoIterator<Item = &'a Rewrite<L, N>>,
        L: 'a,
        N: 'a,
    {
        let mut runner = self.runner.run(rules);
        // Release hook closures immediately so any captured state (e.g. rolling
        // snapshots) has refcount 1 and is not held past `run`.
        runner.hooks.clear();
        runner.hooks.shrink_to_fit();

        let raw_stop = runner
            .stop_reason
            .take()
            .expect("finished egg runner sets stop_reason");
        let final_reading = self.memory.sample();

        let stop_reason = match raw_stop {
            egg::StopReason::Saturated => {
                if let Some(obs) = self.memory.check_reading(final_reading) {
                    StopReason::MemoryLimit(obs)
                } else {
                    StopReason::Saturated
                }
            }
            egg::StopReason::IterationLimit(n) => StopReason::IterationLimit(n),
            egg::StopReason::NodeLimit(n) => StopReason::NodeLimit(n),
            egg::StopReason::TimeLimit(t) => StopReason::TimeLimit(t),
            egg::StopReason::Other(msg) if msg == DEFERRED_MEMORY_SENTINEL => {
                // Pop the dummy iteration entered only so Hook 0 could abort
                // after `apply_rewrite` crossed `absolute_limit`.
                runner.iterations.pop();
                let obs = self
                    .memory
                    .tripped_reading
                    .get()
                    .expect("deferred memory stop recorded tripped reading");
                StopReason::MemoryLimit(obs)
            }
            egg::StopReason::Other(msg) if msg == MEMORY_LIMIT_SENTINEL => {
                let obs = self
                    .memory
                    .tripped_reading
                    .get()
                    .expect("memory stop recorded tripped reading");
                StopReason::MemoryLimit(obs)
            }
            egg::StopReason::Other(msg) => StopReason::Other(msg),
        };

        let memory = MemoryReport {
            final_reading,
            peak_reading: self.memory.peak_reading.get(),
            absolute_limit: self.memory.absolute_limit,
        };

        FinishedRun {
            runner,
            stop_reason,
            memory,
        }
    }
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
    pub fn build_runner<L: Language, N: Analysis<L> + Default, D: IterationData<L, N>>(
        &self,
    ) -> TrackedRunner<L, N, D> {
        let mut runner =
            TrackedRunner::<L, N, D>::new(N::default(), utils::live_heap_bytes, self.max_memory)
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

/// Run eqsat and, when `track_prev` is `true`, retain a compact snapshot of the
/// last distinct boundary before the final e-graph.
/// Returns `None` when too few iterations or distinct states exist.
///
/// # Panics
///
/// Panics if internal hook or snapshot invariants are violated.
pub fn run<'a, L, N, R>(
    start: &RecExpr<L>,
    rules: R,
    config: &EqsatConfig,
    track_prev: bool,
) -> Option<EqsatResult<L, N>>
where
    L: Language + 'a,
    N: Analysis<L> + Default + 'a,
    R: IntoIterator<Item = &'a Rewrite<L, N>>,
{
    let mut tracked = config.build_runner::<L, N, Boundary>().with_expr(start);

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
    if config.print_success_iters {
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

    if iter_data.len() < MIN_ITERS {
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

/// Run `runner` under `catch_unwind`, returning the finished run or `None` if
/// `runner.run` panicked.
pub fn run_catching_panic<L: Language, N: Analysis<L>, D: IterationData<L, N>>(
    runner: TrackedRunner<L, N, D>,
    rules: &[Rewrite<L, N>],
) -> Option<FinishedRun<L, N, D>> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner.run(rules))).ok()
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

    runner.runner.egraph.rebuild();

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
    mut runner: TrackedRunner<L, N, ()>,
    goal: &RecExpr<L>,
    rules: &[Rewrite<L, N>],
    context: std::fmt::Arguments,
) -> Result<RunStats, AttemptError> {
    let goal_clone = goal.clone();
    // Insert right after Hook 0 (`memory_hook`) so deferred/iteration-start
    // memory stops run first, while `goal_reached` precedes `print_success_iters`.
    runner.runner.hooks.insert(
        1,
        Box::new(move |r: &mut Runner<L, N, ()>| {
            let root = r.roots[0];
            if goal_reached(&goal_clone, &r.egraph, root) {
                return Err("goal found".to_owned());
            }
            Ok(())
        }),
    );

    let Some(mut finished) = run_catching_panic(runner, rules) else {
        eprintln!("Panic caught during verification for {context}");
        return Err(AttemptError::PanicWhileAttempt);
    };
    finished.runner.egraph.rebuild();
    let root = finished.runner.roots[0];
    let reached = goal_reached(goal, &finished.runner.egraph, root);
    let stats = RunStats {
        iterations: finished.runner.iterations,
        nodes: finished.runner.egraph.total_number_of_nodes(),
        classes: finished.runner.egraph.classes().len(),
        allocated: finished.memory.final_reading,
        peak_allocated: finished.memory.peak_reading,
    };
    if reached {
        Ok(stats)
    } else {
        Err(AttemptError::Unreached {
            stop_reason: finished.stop_reason,
            stats,
        })
    }
}

fn add_with_root_union<L: Language, N: Analysis<L>, D: IterationData<L, N>>(
    mut runner: TrackedRunner<L, N, D>,
    guides: &[Guide<L>],
) -> TrackedRunner<L, N, D> {
    for guide in guides {
        runner = runner.with_expr(guide.expr());
    }

    // Union all guide roots together before running
    for &root in &runner.runner.roots[1..] {
        runner.runner.egraph.union(runner.runner.roots[0], root);
    }
    runner
}

fn add_with_full_union<L: Language, N: Analysis<L>, D: IterationData<L, N>>(
    mut runner: TrackedRunner<L, N, D>,
    guides: &[Guide<L>],
) -> TrackedRunner<L, N, D> {
    let mut origin_to_new_ids: HashMap<Id, Vec<Id>> = HashMap::default();

    for guide in guides {
        let new_root =
            add_uncanon_remember(&mut runner.runner.egraph, guide, &mut origin_to_new_ids);
        runner.runner.roots.push(new_root);
    }

    // Union all nodes that shared an eclass in the original egraph
    for new_ids in origin_to_new_ids.values() {
        if let Some((&first, rest)) = new_ids.split_first() {
            for &id in rest {
                runner.runner.egraph.union(first, id);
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

    // jemalloc stats and mock sample queues are process-wide, so keep
    // memory-tracker tests from perturbing one another.
    static HEAP_TEST_LOCK: Mutex<()> = Mutex::new(());
    static MOCK_SAMPLES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    fn pop_mock_sample() -> u64 {
        MOCK_SAMPLES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(0)
    }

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

        let result = run::<Math, (), _>(&start, rules.iter(), &config, true)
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

        let result = run::<Math, (), _>(&start, rules.iter(), &config, true)
            .expect("three growing iterations should produce a previous index");
        assert_eq!(result.stop_reason(), &StopReason::IterationLimit(3));
        let prev = result.prev_index();

        let a = prev.lookup(math::sym("a")).unwrap();
        let c = prev
            .lookup(math::sym("c"))
            .expect("iter 1 already added c");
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
    fn transient_search_crossing_aborts_immediately_and_retains_peak() {
        let _guard = HEAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // init=90, iter0 BeforeHooks=100, AfterRuleSearch=500 (>= 400 -> abort!), final=120.
        *MOCK_SAMPLES.lock().unwrap_or_else(|e| e.into_inner()) = vec![90, 100, 500, 120];
        let rule = egg::rewrite!("expand"; "?a" => "(ln ?a)");
        let finished = TrackedRunner::<Math, (), ()>::new((), pop_mock_sample, Some(400))
            .with_expr(&"x".parse().unwrap())
            .with_iter_limit(5)
            .run([&rule]);

        assert_eq!(finished.stop_reason, StopReason::MemoryLimit(500));
        assert_eq!(finished.runner.iterations.len(), 1);
        assert_eq!(finished.memory.peak_reading, 500);
        assert_eq!(finished.memory.final_reading, 120);
    }

    #[test]
    fn apply_crossing_skips_remaining_rules_and_pops_deferred_iteration() {
        let _guard = HEAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // init=90, iter0 BeforeHooks=100, search r1=150, search r2=160,
        // apply r1=450 (>= 400 -> r2 skipped, deferred stop), final=180.
        *MOCK_SAMPLES.lock().unwrap_or_else(|e| e.into_inner()) =
            vec![90, 100, 150, 160, 450, 180];
        let rules = [
            egg::rewrite!("r1"; "a" => "b"),
            egg::rewrite!("r2"; "a" => "c"),
        ];
        let finished = TrackedRunner::<Math, (), ()>::new((), pop_mock_sample, Some(400))
            .with_expr(&"a".parse().unwrap())
            .with_iter_limit(5)
            .run(rules.iter());

        assert_eq!(finished.stop_reason, StopReason::MemoryLimit(450));
        assert_eq!(finished.runner.iterations.len(), 1);
        assert!(finished.runner.egraph.lookup(math::sym("b")).is_some());
        assert!(
            finished.runner.egraph.lookup(math::sym("c")).is_none(),
            "r2 must be skipped once r1 crosses max_memory"
        );
        assert_eq!(finished.memory.peak_reading, 450);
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
        let runner =
            TrackedRunner::<Math, ConstantFold, ()>::new(ConstantFold, utils::live_heap_bytes, None);
        std::hint::black_box(&held);
        let reading = runner.sample_memory();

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

        let reading = runner.sample_memory();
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
