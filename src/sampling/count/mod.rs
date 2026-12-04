//! Size-layered term counting.
//!
//! Because an e-node costs one, counts at a size depend only on smaller sizes,
//! handling cyclic e-graphs without a fixpoint. Incremental stepping via
//! shortest-path context cost `ctx(c)` activates classes lazily and computes
//! only the sizes reachable below the exact winning root size.
//! See `docs/egraph_counting.md`.

pub(super) mod novel;
mod search;
pub(super) mod whole;

use std::hash::Hash;

use num_bigint::BigUint;
use smallvec::SmallVec;

use crate::sampling;
use crate::utils::HashMap;

/// Size-layered histograms plus a sparse suffix convolution cache populated
/// only for nodes with arity >= 3.
///
/// For an `m`-ary node (`m >= 3`), `suffix[node_key]` stores suffix positions
/// `1..m - 1` (`m - 2` tables), extended by one tightened total per step.
/// Nodes of arity <= 2 need no suffix tables, so `suffix` stays empty for
/// binary-or-less languages.
pub(super) struct LayerTable<K, N> {
    pub(super) data: HashMap<K, HashMap<usize, BigUint>>,
    pub(super) suffix: HashMap<N, Vec<HashMap<usize, BigUint>>>,
}

impl<K, N> LayerTable<K, N> {
    pub(super) fn new() -> Self {
        Self {
            data: HashMap::default(),
            suffix: HashMap::default(),
        }
    }

    /// Consume the table, returning the histograms and dropping any suffix cache.
    pub(super) fn into_data(self) -> HashMap<K, HashMap<usize, BigUint>> {
        self.data
    }
}

impl<K: Eq + Hash, N: Eq + Hash> LayerTable<K, N> {
    /// Number of ways `children` can sum to `total`, or `None` if zero,
    /// extending the sparse suffix cache when `children.len() >= 3`.
    ///
    /// See [`node_count_with`] for preconditions and tightened suffix targets.
    pub(super) fn node_count<M>(
        &mut self,
        node_key: N,
        children: &[K],
        total: usize,
        child_min: M,
    ) -> Option<BigUint>
    where
        M: FnMut(&K) -> usize,
    {
        node_count_with(
            &mut self.suffix,
            node_key,
            children,
            total,
            |k| self.data.get(k),
            child_min,
        )
    }
}

/// Number of ways `children` can sum to `total` using `hist_of`, or `None` if
/// zero, extending `suffix` when `children.len() >= 3`.
///
/// For an `m`-ary node (`m >= 3`), suffix table `j` (`0 <= j < m - 2`,
/// covering children `j + 1..m`) is evaluated at the tightened target
/// `t_j = total - sum_{r=0..=j} child_min(children[r])`, avoiding oversized
/// suffix entries above what the prefix can ever query.
///
/// Precondition: the node fits `total` (`sum_r child_min(children[r]) <= total`)
/// and callers invoke `node_count_with` at consecutive `total`s starting from
/// `sum_r child_min(children[r])` in ascending order without gaps.
pub(super) fn node_count_with<'a, K, N, F, M>(
    suffix: &mut HashMap<N, Vec<HashMap<usize, BigUint>>>,
    node_key: N,
    children: &[K],
    total: usize,
    hist_of: F,
    mut child_min: M,
) -> Option<BigUint>
where
    N: Eq + Hash,
    F: Fn(&K) -> Option<&'a HashMap<usize, BigUint>>,
    M: FnMut(&K) -> usize,
{
    sampling::convolve_slice_at(children, total, &hist_of, |first, middle, last| {
        let prefix_mins = middle
            .iter()
            .scan(child_min(first), |acc, m| {
                let prev = *acc;
                *acc += child_min(m);
                Some(prev)
            })
            .collect::<SmallVec<[_; 4]>>();

        let tables = suffix
            .entry(node_key)
            .or_insert_with(|| vec![HashMap::default(); middle.len()]);
        // `tables[j]` is suffix position `j + 1` (children `j + 1..m`).
        for j in (0..tables.len()).rev() {
            let target = total - prefix_mins[j];
            debug_assert!(target >= 2);
            let Some(child_hist) = hist_of(&middle[j]) else {
                continue;
            };
            let (head, tail) = tables.split_at_mut(j + 1);
            let Some(rest) = tail.first().or_else(|| hist_of(last)) else {
                continue;
            };
            let c = sampling::convolve_entry(child_hist, rest, target);
            if c != BigUint::ZERO {
                head[j].insert(target, c);
            }
        }
        Some(sampling::convolve_entry(hist_of(first)?, &tables[0], total))
    })
}
