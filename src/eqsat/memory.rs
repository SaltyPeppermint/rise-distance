use std::cell::Cell;
use std::rc::Rc;

use egg::{
    Analysis, BackoffScheduler, EGraph, Language, Rewrite, RewriteScheduler, RunnerLimits,
    SearchMatches,
};
use serde::Serialize;

use crate::utils;

pub const MEMORY_LIMIT_SENTINEL: &str = "__rise_memory_limit__";
pub const DEFERRED_MEMORY_SENTINEL: &str = "__rise_deferred_memory_limit__";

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

pub struct MemoryState {
    absolute_limit: Option<u64>,
    latest: Cell<u64>,
    peak_reading: Cell<u64>,
    tripped_reading: Cell<Option<u64>>,
    deferred_from_apply: Cell<bool>,
}

impl MemoryState {
    pub fn new(absolute_limit: Option<u64>) -> Self {
        let initial = utils::live_heap_bytes();
        Self {
            absolute_limit,
            latest: Cell::new(initial),
            peak_reading: Cell::new(initial),
            tripped_reading: Cell::new(None),
            deferred_from_apply: Cell::new(false),
        }
    }

    pub fn sample(&self) -> u64 {
        let reading = utils::live_heap_bytes();
        self.latest.set(reading);
        self.peak_reading.set(self.peak_reading.get().max(reading));
        reading
    }

    pub fn check_reading(&self, reading: u64) -> Option<u64> {
        if self.absolute_limit.is_some_and(|limit| reading >= limit) {
            if self.tripped_reading.get().is_none() {
                self.tripped_reading.set(Some(reading));
            }
            Some(self.tripped_reading.get().unwrap_or(reading))
        } else {
            None
        }
    }

    pub const fn deferred_from_apply(&self) -> bool {
        self.deferred_from_apply.get()
    }

    pub const fn peak_reading(&self) -> u64 {
        self.peak_reading.get()
    }

    pub const fn tripped_reading(&self) -> Option<u64> {
        self.tripped_reading.get()
    }

    pub const fn absolute_limit(&self) -> Option<u64> {
        self.absolute_limit
    }
}

/// Wraps [`BackoffScheduler`] to sample process live heap after every rule's
/// search and application without patching `egg`.
pub struct MemoryScheduler {
    inner: BackoffScheduler,
    memory: Rc<MemoryState>,
}

impl MemoryScheduler {
    pub const fn new(inner: BackoffScheduler, memory: Rc<MemoryState>) -> Self {
        Self { inner, memory }
    }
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
            let ms = <Self as RewriteScheduler<L, N>>::search_rewrite(self, iteration, egraph, rw);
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
