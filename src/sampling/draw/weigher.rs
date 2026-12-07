use num_bigint::BigUint;
use rand::RngExt;
use smallvec::SmallVec;

use super::DrawCursor;
use crate::cli::Policy;

/// Local selection distribution over feasible derivation choices.
#[derive(Clone, Copy)]
pub enum Weigher {
    Uniform,
    Count,
}

impl From<Policy> for Weigher {
    fn from(policy: Policy) -> Self {
        match policy {
            Policy::Count => Self::Count,
            Policy::Uniform | Policy::Smallest => Self::Uniform,
        }
    }
}

impl Weigher {
    /// Pick an index into `candidates`, each having strictly positive counts.
    ///
    /// When `rest_total` is `Some(rt)`, choices whose capacity
    /// `local_count * rt` is already exhausted at `cursor` are excluded.
    /// When `rest_total` is `None`, `cursor` has no prior draws and every
    /// candidate has `used == 0`.
    pub fn pick(
        self,
        candidates: &[Choice<'_>],
        rest_total: Option<&BigUint>,
        cursor: &mut DrawCursor<'_>,
    ) -> usize {
        match self {
            Self::Uniform => Self::pick_uniform(candidates, rest_total, cursor),
            Self::Count => Self::pick_count(candidates, rest_total, cursor),
        }
    }

    /// Pick one `(key, item)` yielded by `visit` using two-pass `O(1)`-memory
    /// streaming, with the exact same distribution and RNG consumption as
    /// [`Self::pick`] over a materialized slice.
    ///
    /// `visit` must yield the same sequence of `(key, count, item)` across both
    /// passes and stop early when [`StreamVisitor::visit`] returns `true`.
    pub fn pick_streaming<T, V>(
        self,
        rest_total: Option<&BigUint>,
        cursor: &mut DrawCursor<'_>,
        mut visit: V,
    ) -> (usize, T)
    where
        V: FnMut(&mut StreamVisitor<'_, '_, T>),
    {
        match self {
            Self::Uniform => {
                let mut feasible = 0usize;
                visit(&mut StreamVisitor {
                    ctx: StreamContext { rest_total, cursor },
                    pass: StreamPass::UniformCount {
                        feasible: &mut feasible,
                    },
                });
                assert!(
                    feasible > 0,
                    "at least one choice has remaining unsampled terms"
                );
                let target = cursor.rng_mut().random_range(0..feasible);
                let mut chosen = None;
                visit(&mut StreamVisitor {
                    ctx: StreamContext { rest_total, cursor },
                    pass: StreamPass::UniformPick {
                        target,
                        seen: 0,
                        chosen: &mut chosen,
                    },
                });
                chosen.expect("target index must be reached on second pass")
            }
            Self::Count => {
                let mut total = BigUint::ZERO;
                visit(&mut StreamVisitor {
                    ctx: StreamContext { rest_total, cursor },
                    pass: StreamPass::CountTotal { total: &mut total },
                });
                assert!(
                    total != BigUint::ZERO,
                    "weights must contain a positive choice"
                );
                let draw = cursor.rng_mut().random_range(BigUint::ZERO..total);
                let mut chosen = None;
                visit(&mut StreamVisitor {
                    ctx: StreamContext { rest_total, cursor },
                    pass: StreamPass::CountPick {
                        draw,
                        prefix: BigUint::ZERO,
                        chosen: &mut chosen,
                    },
                });
                chosen.expect("draw must be reached on second pass")
            }
        }
    }

    fn pick_uniform(
        candidates: &[Choice<'_>],
        rest_total: Option<&BigUint>,
        cursor: &mut DrawCursor<'_>,
    ) -> usize {
        let Some(rt) = rest_total else {
            return cursor.rng_mut().random_range(0..candidates.len());
        };
        let feasible = candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, choice)| choice.has_room(rt, cursor).then_some(idx))
            .collect::<SmallVec<[usize; 16]>>();
        assert!(
            !feasible.is_empty(),
            "at least one choice has remaining unsampled terms"
        );
        feasible[cursor.rng_mut().random_range(0..feasible.len())]
    }

    fn pick_count(
        candidates: &[Choice<'_>],
        rest_total: Option<&BigUint>,
        cursor: &mut DrawCursor<'_>,
    ) -> usize {
        let cumulative: SmallVec<[BigUint; 16]> = candidates
            .iter()
            .scan(BigUint::ZERO, |total, choice| {
                *total += choice.remaining_weight(rest_total, cursor);
                Some(total.clone())
            })
            .collect();
        let total = cumulative
            .last()
            .filter(|t| **t != BigUint::ZERO)
            .expect("weights must contain a positive choice");
        let draw = cursor.rng_mut().random_range(BigUint::ZERO..total.clone());
        cumulative.partition_point(|prefix| *prefix <= draw)
    }
}

/// One feasible child-size split candidate with trie edge `key` and local
/// derivation count `count * rest`.
#[derive(Clone, Copy)]
pub struct Choice<'a> {
    pub key: usize,
    count: &'a BigUint,
    pub rest: &'a BigUint,
}

impl<'a> Choice<'a> {
    #[must_use]
    pub const fn child_size(key: usize, child_count: &'a BigUint, rest_count: &'a BigUint) -> Self {
        Self {
            key,
            count: child_count,
            rest: rest_count,
        }
    }

    fn has_room(&self, rest_total: &BigUint, cursor: &DrawCursor<'_>) -> bool {
        product_exceeds(&[self.count, self.rest, rest_total], cursor.used(self.key))
    }

    fn remaining_weight(&self, rest_total: Option<&BigUint>, cursor: &DrawCursor<'_>) -> BigUint {
        let local = self.count * self.rest;
        let Some(rt) = rest_total else {
            return local;
        };
        let used = cursor.used(self.key);
        let mut cap = local * rt;
        debug_assert!(
            u64::try_from(&cap).ok().is_none_or(|v| v >= used),
            "used ({used}) exceeded capacity ({cap})"
        );
        cap -= used;
        cap
    }
}

/// Concrete two-pass visitor for [`Weigher::pick_streaming`] (avoids `dyn`).
pub struct StreamVisitor<'a, 'c, T> {
    ctx: StreamContext<'a, 'c>,
    pass: StreamPass<'a, T>,
}

impl<T> StreamVisitor<'_, '_, T> {
    /// Inspect one candidate `(key, count, item)`. Returns `true` when the
    /// winning candidate has been selected and streaming can stop early.
    pub fn visit(&mut self, key: usize, count: &BigUint, item: T) -> bool {
        match &mut self.pass {
            StreamPass::UniformCount { feasible } => {
                if self.ctx.has_room(key, count) {
                    **feasible += 1;
                }
                false
            }
            StreamPass::UniformPick {
                target,
                seen,
                chosen,
            } => {
                if self.ctx.has_room(key, count) {
                    if *seen == *target {
                        **chosen = Some((key, item));
                        return true;
                    }
                    *seen += 1;
                }
                false
            }
            StreamPass::CountTotal { total } => {
                **total += self.ctx.remaining_weight(key, count);
                false
            }
            StreamPass::CountPick {
                draw,
                prefix,
                chosen,
            } => {
                *prefix += self.ctx.remaining_weight(key, count);
                if *prefix > *draw {
                    **chosen = Some((key, item));
                    return true;
                }
                false
            }
        }
    }
}

struct StreamContext<'a, 'c> {
    rest_total: Option<&'a BigUint>,
    cursor: &'a DrawCursor<'c>,
}

impl StreamContext<'_, '_> {
    fn has_room(&self, key: usize, count: &BigUint) -> bool {
        self.rest_total
            .is_none_or(|rt| product_exceeds(&[count, rt], self.cursor.used(key)))
    }

    fn remaining_weight(&self, key: usize, count: &BigUint) -> BigUint {
        let Some(rt) = self.rest_total else {
            return count.clone();
        };
        let used = self.cursor.used(key);
        let mut cap = count * rt;
        debug_assert!(
            u64::try_from(&cap).ok().is_none_or(|v| v >= used),
            "used ({used}) exceeded capacity ({cap})"
        );
        cap -= used;
        cap
    }
}

enum StreamPass<'a, T> {
    UniformCount {
        feasible: &'a mut usize,
    },
    UniformPick {
        target: usize,
        seen: usize,
        chosen: &'a mut Option<(usize, T)>,
    },
    CountTotal {
        total: &'a mut BigUint,
    },
    CountPick {
        draw: BigUint,
        prefix: BigUint,
        chosen: &'a mut Option<(usize, T)>,
    },
}

/// True iff the product of positive `factors` strictly exceeds `used`.
fn product_exceeds(factors: &[&BigUint], used: u64) -> bool {
    if used == 0 {
        return true;
    }
    let limit = u128::from(used);
    let mut prod: u128 = 1;
    for factor in factors {
        debug_assert!(
            **factor != BigUint::ZERO,
            "candidate count must be positive"
        );
        let Ok(value) = u64::try_from(*factor) else {
            return true;
        };
        if value > used {
            return true;
        }
        prod = prod.saturating_mul(u128::from(value));
        if prod > limit {
            return true;
        }
    }
    false
}
