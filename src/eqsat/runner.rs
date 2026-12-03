use std::rc::Rc;
use std::time::Duration;

use egg::{
    Analysis, BackoffScheduler, EGraph, Id, IterationData, Language, RecExpr, Rewrite, Runner,
};

use crate::eqsat::memory::{
    DEFERRED_MEMORY_SENTINEL, MEMORY_LIMIT_SENTINEL, MemoryReport, MemoryScheduler, MemoryState,
};
use crate::eqsat::{AttemptError, FinishedRun, RunStats, StopReason};
use crate::origin::Guide;
use crate::utils::HashMap;

/// [`Runner`] paired with hook- and scheduler-driven live-heap tracking.
pub struct TrackedRunner<L: Language, N: Analysis<L>, D = ()> {
    pub runner: Runner<L, N, D>,
    memory: Rc<MemoryState>,
}

impl<L: Language, N: Analysis<L>, D: IterationData<L, N>> TrackedRunner<L, N, D> {
    /// Create a memory-tracked [`Runner`] with [`BackoffScheduler`] and `Hook 0`
    /// enforcing `absolute_limit` at iteration start.
    #[must_use]
    pub fn new(analysis: N, absolute_limit: Option<u64>) -> Self {
        let memory = Rc::new(MemoryState::new(absolute_limit));
        let scheduler = MemoryScheduler::new(BackoffScheduler::default(), Rc::clone(&memory));
        let hook_memory = Rc::clone(&memory);
        let runner = Runner::<L, N, D>::new(analysis)
            .with_scheduler(scheduler)
            .with_hook(move |_| {
                if hook_memory.deferred_from_apply() {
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

    /// Add each guide as its own root, then union all roots with the first.
    #[must_use]
    pub fn with_guides_root_union(mut self, guides: &[Guide<L>]) -> Self {
        for guide in guides {
            self = self.with_expr(guide.expr());
        }

        for &root in &self.runner.roots[1..] {
            self.runner.egraph.union(self.runner.roots[0], root);
        }
        self
    }

    /// Add each guide uncanonically, then union all nodes that shared an
    /// e-class in the guides' origin e-graph.
    #[must_use]
    pub fn with_guides_full_union(mut self, guides: &[Guide<L>]) -> Self {
        let mut origin_to_new_ids: HashMap<Id, Vec<Id>> = HashMap::default();

        for guide in guides {
            let new_root =
                add_uncanon_remember(&mut self.runner.egraph, guide, &mut origin_to_new_ids);
            self.runner.roots.push(new_root);
        }

        for new_ids in origin_to_new_ids.values() {
            if let Some((&first, rest)) = new_ids.split_first() {
                for &id in rest {
                    self.runner.egraph.union(first, id);
                }
            }
        }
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
                    .tripped_reading()
                    .expect("deferred memory stop recorded tripped reading");
                StopReason::MemoryLimit(obs)
            }
            egg::StopReason::Other(msg) if msg == MEMORY_LIMIT_SENTINEL => {
                let obs = self
                    .memory
                    .tripped_reading()
                    .expect("memory stop recorded tripped reading");
                StopReason::MemoryLimit(obs)
            }
            egg::StopReason::Other(msg) => StopReason::Other(msg),
        };

        let memory = MemoryReport {
            final_reading,
            peak_reading: self.memory.peak_reading(),
            absolute_limit: self.memory.absolute_limit(),
        };

        FinishedRun {
            runner,
            stop_reason,
            memory,
        }
    }

    /// Run `runner` under `catch_unwind`, returning the finished run or `None` if
    /// `runner.run` panicked.
    pub fn run_catching_panic(self, rules: &[Rewrite<L, N>]) -> Option<FinishedRun<L, N, D>> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run(rules))).ok()
    }
}

impl<L: Language + 'static, N: Analysis<L>> TrackedRunner<L, N, ()> {
    /// Run `rules` until `goal` is reached or a limit stops the run, then report
    /// the final e-graph.
    pub fn run_until_goal(
        mut self,
        goal: RecExpr<L>,
        rules: &[Rewrite<L, N>],
        context: std::fmt::Arguments,
    ) -> Result<RunStats, AttemptError> {
        fn goal_reached<L: Language, N: Analysis<L>>(
            goal: &RecExpr<L>,
            egraph: &EGraph<L, N>,
            root: Id,
        ) -> bool {
            egraph
                .lookup_expr(goal)
                .is_some_and(|e| egraph.find(e) == egraph.find(root))
        }

        let goal = Rc::new(goal);
        let hook_goal = Rc::clone(&goal);
        // Insert right after Hook 0 (`memory_hook`) so deferred/iteration-start
        // memory stops run first, while `goal_reached` precedes `print_success_iters`.
        self.runner.hooks.insert(
            1,
            Box::new(move |r: &mut Runner<L, N, ()>| {
                if goal_reached(&hook_goal, &r.egraph, r.roots[0]) {
                    return Err("goal found".to_owned());
                }
                Ok(())
            }),
        );

        let Some(mut finished) = self.run_catching_panic(rules) else {
            eprintln!("Panic caught during verification for {context}");
            return Err(AttemptError::PanicWhileAttempt);
        };
        finished.runner.egraph.rebuild();
        let root = finished.runner.roots[0];
        let reached = goal_reached(&goal, &finished.runner.egraph, root);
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
    use super::*;
    use crate::langs::math::{ConstantFold, Math};

    /// Readings include heap allocated before the runner.
    #[test]
    fn readings_include_heap_held_before_the_runner_existed() {
        const BYTES: usize = 32 * 1024 * 1024;
        const PAGE_SIZE: usize = 4096;

        let mut held = vec![0_u8; BYTES];
        for byte in held.iter_mut().step_by(PAGE_SIZE) {
            *byte = 1;
        }
        let runner = TrackedRunner::<Math, ConstantFold, ()>::new(ConstantFold, None);
        std::hint::black_box(&held);
        let reading = runner.memory.sample();

        assert!(
            reading >= BYTES as u64,
            "pre-existing heap was excluded from the absolute reading: {reading}"
        );
    }
}
