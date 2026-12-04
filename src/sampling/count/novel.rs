//! Novel-reachable term counts.
//!
//! A current term is novel when no previous e-class can extract it.

use egg::{Analysis, EGraph, Id, Language};
use num_bigint::BigUint;
use smallvec::SmallVec;

use super::LayerTable;
use super::search::{self, IncrementalScan};
use super::whole::{ClassHistograms, WholeScan};
use crate::previous::{PrevId, PrevSnapshot};
use crate::sampling::INLINE_ARITY;
use crate::utils::{HashMap, HashSet};

/// A live canonical `prev` e-node belonging to one `PrevId`.
///
/// Stored as its canonical `curr` image's index in `curr[find_curr(pc)].nodes`
/// plus its canonical `prev` child classes, avoiding cloning `L` e-nodes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PrevNode {
    pub(crate) node_idx: usize,
    pub(crate) prev_children: SmallVec<[PrevId; INLINE_ARITY]>,
}

/// Shared extraction counts for changed classes, keyed by `PrevId` alone.
///
/// Every `prev` class `pc` maps to a unique `curr` class `curr.find(pc.raw())`,
/// so `joint(c, pc, s) = 0` whenever `c != curr.find(pc.raw())`.
type JointTable = HashMap<PrevId, HashMap<usize, BigUint>>;

/// Joint and novel counts plus live per-`pc` previous e-node lists.
#[derive(Debug)]
pub struct NovelTermCount {
    /// Shared extraction counts for changed classes, keyed by `PrevId`.
    joint: JointTable,

    /// Whole extraction counts for active unchanged classes (`c ∈ U`).
    /// For `c ∈ U`, `joint(c, phi(c), s) = whole(c, s)` and `novel(c, s) = 0`,
    /// so we store only this histogram and zero `joint`/`prev_nodes` entries.
    unchanged_whole: ClassHistograms,

    /// Previous classes sharing an extraction with each current class
    /// (filtered to `pc`s with non-empty shared counts within the final budgets).
    cover: HashMap<Id, Vec<PrevId>>,

    /// Per changed `PrevId`: live, deduplicated `prev` e-nodes sorted by
    /// `(node_idx, prev_children)`, retained for drawing.
    prev_nodes: HashMap<PrevId, Vec<PrevNode>>,

    /// Novel extraction counts by current class and size.
    /// `data[c][s] = whole[c][s] - sum_pc joint[pc][s]` (empty for `c ∈ U`).
    data: ClassHistograms,
}

/// Per-class ownership summary from scanning raw nodes `0..prev_raw_count`.
#[derive(Clone, Copy)]
enum PrevOwner {
    One(PrevId),
    Multiple,
}

/// Compact CSR index mapping each changed, non-brand-new reachable `curr` class
/// to its raw node indices in `0..prev_raw_count`.
struct GroupedPrevRaw {
    class_to_slot: HashMap<Id, usize>,
    offsets: Vec<usize>,
    raw_ids: Vec<u32>,
}

impl GroupedPrevRaw {
    fn build<L: Language, N: Analysis<L>>(
        curr: &EGraph<L, N>,
        prev_raw_count: usize,
        reachable: &HashSet<Id>,
        unchanged: &HashMap<Id, PrevId>,
        owners: &HashMap<Id, PrevOwner>,
    ) -> Self {
        let mut class_to_slot = HashMap::default();
        for &c in reachable {
            if !unchanged.contains_key(&c) && owners.contains_key(&c) {
                let slot = class_to_slot.len();
                class_to_slot.insert(c, slot);
            }
        }
        let num_classes = class_to_slot.len();
        if num_classes == 0 {
            return Self {
                class_to_slot,
                offsets: Vec::new(),
                raw_ids: Vec::new(),
            };
        }

        let mut counts = vec![0; num_classes];
        for raw_idx in 0..prev_raw_count {
            let c = curr.find(Id::from(raw_idx));
            if let Some(&slot) = class_to_slot.get(&c) {
                counts[slot] += 1;
            }
        }

        let mut offsets = Vec::with_capacity(num_classes + 1);
        let mut running = 0;
        for &count in &counts {
            offsets.push(running);
            running += count;
        }
        offsets.push(running);

        let mut cursor = offsets[..num_classes].to_vec();
        let mut raw_ids = vec![0; running];
        for raw_idx in 0..prev_raw_count {
            let c = curr.find(Id::from(raw_idx));
            if let Some(&slot) = class_to_slot.get(&c) {
                raw_ids[cursor[slot]] =
                    u32::try_from(raw_idx).expect("raw e-node index fits in u32");
                cursor[slot] += 1;
            }
        }

        Self {
            class_to_slot,
            offsets,
            raw_ids,
        }
    }

    fn raw_nodes_of(&self, class: Id) -> &[u32] {
        let Some(&slot) = self.class_to_slot.get(&class) else {
            return &[];
        };
        &self.raw_ids[self.offsets[slot]..self.offsets[slot + 1]]
    }
}

/// Coinductively compute the unchanged set `U` among classes reachable from
/// `root` using raw-node indices (exact under pruning analyses and cycles).
///
/// Returns `(reachable, unchanged, owners)` where `unchanged` maps each
/// `c ∈ U` to its unique `prev` class `phi(c)`.
fn classify_reachable<L: Language, N: Analysis<L>>(
    curr: &EGraph<L, N>,
    prev: &PrevSnapshot,
    root: Id,
) -> (HashSet<Id>, HashMap<Id, PrevId>, HashMap<Id, PrevOwner>) {
    let prev_raw_count = prev.raw_node_count();
    let total_raw_count = curr.nodes().len();
    assert!(
        prev_raw_count <= total_raw_count,
        "previous boundary contains more raw nodes than the final e-graph"
    );

    // 1. Collect reachable classes and reverse edges among them.
    let mut reachable = HashSet::default();
    let mut parents = HashMap::default();
    let mut stack = vec![root];
    reachable.insert(root);
    while let Some(c) = stack.pop() {
        for node in &curr[c].nodes {
            for &ch in node.children() {
                let child = curr.find(ch);
                parents.entry(child).or_insert_with(Vec::new).push(c);
                if reachable.insert(child) {
                    stack.push(child);
                }
            }
        }
    }

    // 2. Condition 1: record `prev` owners per reachable `curr` class.
    let mut owners = HashMap::default();
    for raw_idx in 0..prev_raw_count {
        let raw_id = Id::from(raw_idx);
        let c = curr.find(raw_id);
        if !reachable.contains(&c) {
            continue;
        }
        let owner = prev.find(raw_id);
        owners
            .entry(c)
            .and_modify(|existing| {
                if let PrevOwner::One(first) = *existing
                    && first != owner
                {
                    *existing = PrevOwner::Multiple;
                }
            })
            .or_insert(PrevOwner::One(owner));
    }

    // 3. Seed `changed` with classes failing Condition 1 (brand-new or merged)
    //    or Condition 2 (any raw node added at index >= prev_raw_count).
    let mut changed = HashSet::default();
    for raw_idx in prev_raw_count..total_raw_count {
        let c = curr.find(Id::from(raw_idx));
        if reachable.contains(&c) {
            changed.insert(c);
        }
    }
    for &c in &reachable {
        if !matches!(owners.get(&c), Some(PrevOwner::One(_))) {
            changed.insert(c);
        }
    }

    // 4. Propagate `changed` upward along reverse edges.
    let mut work = changed.iter().copied().collect::<Vec<_>>();
    while let Some(c) = work.pop() {
        if let Some(ps) = parents.get(&c) {
            for &p in ps {
                if changed.insert(p) {
                    work.push(p);
                }
            }
        }
    }

    // 5. Remaining reachable classes form the coinductive unchanged set `U`.
    let mut unchanged = HashMap::default();
    for &c in &reachable {
        if !changed.contains(&c) {
            let PrevOwner::One(phi_c) = owners[&c] else {
                unreachable!("unchanged class must have a unique prev owner");
            };
            unchanged.insert(c, phi_c);
        }
    }

    (reachable, unchanged, owners)
}

struct NovelScan<'a, L: Language, N: Analysis<L>> {
    curr: &'a EGraph<L, N>,
    prev: &'a PrevSnapshot,
    unchanged: HashMap<Id, PrevId>,
    grouped_raw: GroupedPrevRaw,
    /// Per active changed `curr` class: `prev` classes with at least one live node.
    class_pcs: HashMap<Id, Vec<PrevId>>,
    /// Per active changed `prev` class: live, deduplicated, sorted `prev` e-nodes.
    prev_nodes: HashMap<PrevId, Vec<PrevNode>>,
    whole: WholeScan<'a, L, N>,
    joint: LayerTable<PrevId, (PrevId, usize)>,
}

impl<L: Language, N: Analysis<L>> NovelScan<'_, L, N> {
    /// Lazily materialize live, deduplicated `prev` e-nodes for a newly
    /// activated changed class.
    fn materialize_prev_nodes(&mut self, class: Id) {
        let raw_ids = self.grouped_raw.raw_nodes_of(class);
        if raw_ids.is_empty() {
            return;
        }

        let curr_nodes = &self.curr[class].nodes;
        debug_assert!(
            curr_nodes.is_sorted(),
            "clean e-graph class nodes must be sorted for binary search"
        );

        let all_raw = self.curr.nodes();
        let mut by_pc = HashMap::default();
        for &raw_idx in raw_ids {
            let raw_usize = raw_idx as usize;
            let raw_node = &all_raw[raw_usize];

            // Pruning-aware liveness filter: a `prev` e-node is live iff its
            // canonical `curr` image is still present in `curr[class].nodes`.
            let live_idx = if raw_node.is_leaf() {
                curr_nodes.binary_search(raw_node)
            } else {
                let img = raw_node.clone().map_children(|ch| self.curr.find(ch));
                curr_nodes.binary_search(&img)
            };
            let Ok(node_idx) = live_idx else {
                continue;
            };

            let pc = self.prev.find(Id::from(raw_usize));
            let prev_children = raw_node
                .children()
                .iter()
                .map(|&ch| self.prev.find(ch))
                .collect();
            by_pc.entry(pc).or_insert_with(Vec::new).push(PrevNode {
                node_idx,
                prev_children,
            });
        }

        if !by_pc.is_empty() {
            let pcs = self.class_pcs.entry(class).or_default();
            for (pc, mut nodes) in by_pc {
                nodes.sort_unstable();
                nodes.dedup();
                self.prev_nodes.insert(pc, nodes);
                pcs.push(pc);
            }
        }
    }
}

impl<L: Language, N: Analysis<L>> IncrementalScan for NovelScan<'_, L, N> {
    type Output = NovelTermCount;

    fn step_class(
        &mut self,
        class: Id,
        size: usize,
        min_sizes: &HashMap<Id, usize>,
    ) -> Option<BigUint> {
        let whole_count = self.whole.step_class_count(class, size, min_sizes);
        if self.unchanged.contains_key(&class) {
            return None;
        }
        if size == min_sizes[&class] {
            self.materialize_prev_nodes(class);
        }

        let mut non_novel = BigUint::ZERO;
        if let Some(pcs) = self.class_pcs.get(&class) {
            let total = size - 1;
            let curr = self.curr;
            let curr_nodes = &curr[class].nodes;
            let whole_data = self.whole.data();
            let unchanged = &self.unchanged;

            for &pc in pcs {
                let nodes = &self.prev_nodes[&pc];
                let mut pc_count = BigUint::ZERO;
                for (prev_node_idx, pn) in nodes.iter().enumerate() {
                    let curr_node = &curr_nodes[pn.node_idx];
                    if !search::node_fits(curr, curr_node, size, min_sizes) {
                        continue;
                    }
                    let joint_data = &self.joint.data;
                    if let Some(c) = super::node_count_with(
                        &mut self.joint.suffix,
                        (pc, prev_node_idx),
                        &pn.prev_children,
                        total,
                        |&child_pc| {
                            let child_c = curr.find(child_pc.raw());
                            if unchanged.contains_key(&child_c) {
                                whole_data.get(&child_c)
                            } else {
                                joint_data.get(&child_pc)
                            }
                        },
                        |&child_pc| min_sizes[&curr.find(child_pc.raw())],
                    ) {
                        pc_count += c;
                    }
                }
                if pc_count != BigUint::ZERO {
                    non_novel += &pc_count;
                    self.joint
                        .data
                        .entry(pc)
                        .or_default()
                        .insert(size, pc_count);
                }
            }
        }

        let whole_count = whole_count?;
        debug_assert!(whole_count >= non_novel);
        let novel = whole_count - non_novel;
        (novel != BigUint::ZERO).then_some(novel)
    }

    fn finish(self) -> Self::Output {
        let curr = self.curr;
        let unchanged = self.unchanged;
        let mut prev_nodes = self.prev_nodes;
        drop(self.grouped_raw);
        drop(self.class_pcs);
        let whole = self.whole.into_data();
        let joint = self.joint.into_data();

        prev_nodes.retain(|pc, _| joint.contains_key(pc));
        prev_nodes.shrink_to_fit();

        NovelTermCount::assemble(curr, whole, joint, unchanged, prev_nodes)
    }
}

impl NovelTermCount {
    /// Find the smallest root size that makes at least `min_extractable` novel
    /// terms available, returning `(max_size, counts)` exact for `max_size`.
    ///
    /// Uses coinductive unchanged-class collapse (exiting immediately with
    /// `Err(0)` when `root ∈ U`), incremental A* stepping via `ctx(c)`, and
    /// `prev`-class refinement with pruning-aware liveness filtering.
    ///
    /// # Errors
    ///
    /// Returns `Err(found)` with the number of novel terms found when no
    /// further novel terms can exist below `min_extractable`.
    pub(crate) fn build<L: Language, N: Analysis<L>>(
        curr: &EGraph<L, N>,
        prev: &PrevSnapshot,
        root: Id,
        min_extractable: usize,
    ) -> Result<(usize, Self), BigUint> {
        assert!(curr.clean);
        let root = curr.find(root);
        let (reachable, unchanged, owners) = classify_reachable(curr, prev, root);
        if unchanged.contains_key(&root) {
            return Err(BigUint::ZERO);
        }

        let grouped_raw =
            GroupedPrevRaw::build(curr, prev.raw_node_count(), &reachable, &unchanged, &owners);
        drop(reachable);
        drop(owners);

        let scan = NovelScan {
            curr,
            prev,
            unchanged,
            grouped_raw,
            class_pcs: HashMap::default(),
            prev_nodes: HashMap::default(),
            whole: WholeScan::new(curr),
            joint: LayerTable::new(),
        };
        search::search_min_size(curr, root, min_extractable, scan)
    }

    fn assemble<L: Language, N: Analysis<L>>(
        curr: &EGraph<L, N>,
        mut whole: ClassHistograms,
        joint: JointTable,
        unchanged: HashMap<Id, PrevId>,
        prev_nodes: HashMap<PrevId, Vec<PrevNode>>,
    ) -> Self {
        let mut cover = HashMap::default();
        // No double-counting: each non-novel term belongs to a unique `prev`
        // class `pc` inside `c = curr.find(pc.raw())`, so
        // `sum_pc joint[pc][s] <= whole[c][s]` always.
        for (&pc, hist) in &joint {
            let c = curr.find(pc.raw());
            cover.entry(c).or_insert_with(Vec::new).push(pc);
            if let Some(whole_hist) = whole.get_mut(&c) {
                for (size, count) in hist {
                    if let Some(total) = whole_hist.get_mut(size) {
                        debug_assert!(*total >= *count);
                        *total -= count;
                    }
                }
            }
        }

        let mut unchanged_whole = ClassHistograms::default();
        for (c, phi_c) in unchanged {
            if let Some(hist) = whole.remove(&c) {
                cover.entry(c).or_default().push(phi_c);
                unchanged_whole.insert(c, hist);
            }
        }

        whole.retain(|_, hist| {
            hist.retain(|_, count| *count != BigUint::ZERO);
            !hist.is_empty()
        });

        Self {
            joint,
            unchanged_whole,
            cover,
            prev_nodes,
            data: whole,
        }
    }

    /// Shared-term histogram for a canonical current/previous class pair.
    pub(crate) fn joint_histogram(
        &self,
        curr_canon: Id,
        prev_id: PrevId,
    ) -> Option<&HashMap<usize, BigUint>> {
        if let Some(hist) = self.unchanged_whole.get(&curr_canon) {
            return Some(hist);
        }
        self.joint.get(&prev_id)
    }

    /// Novel histogram for a canonical current class.
    pub(crate) fn novel_histogram(&self, curr_canon: Id) -> Option<&HashMap<usize, BigUint>> {
        self.data.get(&curr_canon)
    }

    /// Whole histograms retained for active unchanged classes (`c ∈ U`).
    pub(crate) const fn unchanged_whole(&self) -> &ClassHistograms {
        &self.unchanged_whole
    }

    /// Whether canonical `curr_canon` is an active unchanged class (`c ∈ U`).
    pub(crate) fn is_unchanged(&self, curr_canon: Id) -> bool {
        self.unchanged_whole.contains_key(&curr_canon)
    }

    /// Live, deduplicated `prev` e-nodes of a changed `prev` class `prev_id`.
    pub(crate) fn prev_nodes_of(&self, prev_id: PrevId) -> &[PrevNode] {
        self.prev_nodes.get(&prev_id).map_or(&[], Vec::as_slice)
    }

    /// Previous classes sharing an extraction with canonical `curr_canon`.
    pub(crate) fn cover_of(&self, curr_canon: Id) -> &[PrevId] {
        self.cover.get(&curr_canon).map_or(&[], Vec::as_slice)
    }

    /// Whether `(curr_canon, node_idx)` with `prev_children` exists as a live
    /// `prev` e-node in any `pc ∈ cover[curr_canon]`.
    pub(crate) fn completes_prev_node(
        &self,
        curr_canon: Id,
        node_idx: usize,
        prev_children: &[PrevId],
    ) -> bool {
        self.cover_of(curr_canon).iter().any(|&pc| {
            self.prev_nodes_of(pc)
                .binary_search_by(|pn| {
                    pn.node_idx
                        .cmp(&node_idx)
                        .then_with(|| pn.prev_children.as_slice().cmp(prev_children))
                })
                .is_ok()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::langs::math::{self, ConstantFold, Math};

    #[test]
    fn cyclic_no_novelty_terminates_without_cap() {
        let mut graph = EGraph::<Math, ()>::new(());
        let a = graph.add(math::sym("a"));
        let fa = graph.add(Math::Ln(a));
        graph.union(a, fa);
        graph.rebuild();
        let prev = PrevSnapshot::capture(&graph);

        let err = NovelTermCount::build(&graph, &prev, a, 1)
            .expect_err("identical cyclic prev/curr has zero novel terms");

        assert_eq!(err, BigUint::ZERO);
    }

    #[test]
    fn union_makes_alternate_extraction_novel() {
        // Build curr with a, b, ln(a) and capture prev (no union yet). Then
        // union a and b in curr so ln(b) becomes a new extraction from the
        // root class.
        let mut curr = EGraph::<Math, ()>::new(());
        let a = curr.add(math::sym("a"));
        let b = curr.add(math::sym("b"));
        let root = curr.add(Math::Ln(a));
        curr.rebuild();
        let prev = PrevSnapshot::capture(&curr);

        curr.union(a, b);
        curr.rebuild();

        let (used_size, novel) = NovelTermCount::build(&curr, &prev, root, 1)
            .expect("expected one novel term at size 2");
        assert_eq!(used_size, 2);

        // The merged a/b class at size 1 has 2 extractions in curr; only "a"
        // is extractable from prev's a-class and only "b" from prev's b-class
        // -> non_novel = 2, novel = 0.
        let ab_class = curr.find(a);
        assert!(
            novel
                .novel_histogram(ab_class)
                .is_none_or(HashMap::is_empty)
        );
        let _ = b;

        // Root: 2 extractions in curr (ln(a), ln(b)). ln(a) is extractable
        // from prev's ln(a); ln(b) is not extractable from any prev class
        // (prev had no ln(b)). So novel = 1.
        let root_canon = curr.find(root);
        assert_eq!(
            novel.novel_histogram(root_canon).unwrap()[&2],
            BigUint::from(1u32)
        );
    }

    #[test]
    fn unchanged_classification_handles_unreachable_and_merged() {
        let mut curr = EGraph::<Math, ()>::new(());
        let a = curr.add(math::sym("a"));
        let b = curr.add(math::sym("b"));
        let c = curr.add(math::sym("c"));
        let ln_c = curr.add(Math::Ln(c));
        let root = curr.add(Math::Add([a, ln_c]));
        let unreachable = curr.add(Math::Sqrt(b));
        curr.rebuild();
        let prev = PrevSnapshot::capture(&curr);

        curr.union(a, b);
        curr.rebuild();

        let root_canon = curr.find(root);
        let (reachable, unchanged, _) = classify_reachable(&curr, &prev, root_canon);
        assert!(!reachable.contains(&curr.find(unreachable)));
        assert!(unchanged.contains_key(&curr.find(c)));
        assert!(unchanged.contains_key(&curr.find(ln_c)));
        assert!(!unchanged.contains_key(&curr.find(a)));
        assert!(!unchanged.contains_key(&root_canon));
    }

    #[test]
    fn ternary_joint_and_novel_counts_across_layers() {
        use egg::SymbolLang;

        // prev: a == g(a), b, c, root = h(a, b, c). Extracts h(g^k(a), b, c)
        // (1 non-novel term at each size >= 4).
        // curr: union(b, c). Now root extracts 4 terms at each size >= 4,
        // leaving 3 novel terms at size 4 and 3 at size 5 (6 total).
        let mut curr = EGraph::<SymbolLang, ()>::default();
        let a = curr.add(SymbolLang::leaf("a"));
        let ga = curr.add(SymbolLang::new("g", vec![a]));
        curr.union(a, ga);
        let b = curr.add(SymbolLang::leaf("b"));
        let c = curr.add(SymbolLang::leaf("c"));
        let root = curr.add(SymbolLang::new("h", vec![a, b, c]));
        curr.rebuild();
        let prev = PrevSnapshot::capture(&curr);

        curr.union(b, c);
        curr.rebuild();

        let (used_size, novel) =
            NovelTermCount::build(&curr, &prev, root, 6).expect("expected 6 novel terms by size 5");
        assert_eq!(used_size, 5);
        // Cyclic `a == g(a)` is unchanged, so it must be collapsed into `unchanged_whole`
        // with zero `joint` / `prev_nodes` entries.
        let a_canon = curr.find(a);
        assert!(novel.is_unchanged(a_canon));
        assert!(novel.novel_histogram(a_canon).is_none());
        assert!(novel.joint.get(&prev.find(a)).is_none());

        let hist = novel.novel_histogram(curr.find(root)).unwrap();
        assert_eq!(hist[&4], BigUint::from(3u32));
        assert_eq!(hist[&5], BigUint::from(3u32));
    }

    #[test]
    fn constant_fold_pruning_preserves_exact_novel_counts() {
        // Under `Math::ConstantFold`, `modify` prunes non-leaf nodes when a
        // class gains constant data.
        // prev: root = (* x 0) (no constant data on `(* x 0)`, so `(* x 0)` is
        //       present in prev).
        // curr: union `(* x 0)` with `0` -> `ConstantFold::modify` prunes
        //       `(* x 0)` and leaves only leaf `0`.
        // Note that `curr[root].nodes.len() == 1 == prev_node_count`, so a
        // cardinality check would falsely classify `root` as unchanged, and
        // skipping the liveness filter would underflow BigUint subtraction.
        let zero_val: math::Constant = "0".parse().unwrap();
        let mut curr = EGraph::<Math, ConstantFold>::new(ConstantFold);
        let x = curr.add(math::sym("x"));
        let zero = curr.add(Math::Constant(zero_val.clone()));
        let mul = curr.add(Math::Mul([x, zero]));
        curr.rebuild();
        let prev = PrevSnapshot::capture(&curr);

        // `mul` is still `(* x 0)` at the prev boundary.
        assert_eq!(curr[curr.find(mul)].nodes.len(), 1);

        // Now fold `(* x 0) => 0` via union + rebuild.
        curr.union(mul, zero);
        curr.rebuild();

        // After pruning, `mul`'s class contains only leaf `0` (which existed
        // in `prev` in `zero`'s class!), so `curr` extracts only `0` (not novel).
        let root = curr.find(mul);
        assert_eq!(curr[root].nodes, vec![Math::Constant(zero_val.clone())]);
        let err = NovelTermCount::build(&curr, &prev, root, 1)
            .expect_err("0 already existed in prev so no novel term exists");
        assert_eq!(err, BigUint::ZERO);

        // Now wrap in a parent: prev has `ln((* x 0))` (size 4); curr folds
        // `(* x 0) => 0`, so `ln(0)` (size 2) is newly extractable and `ln((* x 0))`
        // is pruned!
        let mut curr2 = EGraph::<Math, ConstantFold>::new(ConstantFold);
        let x2 = curr2.add(math::sym("x"));
        let zero2 = curr2.add(Math::Constant(zero_val));
        let mul2 = curr2.add(Math::Mul([x2, zero2]));
        let ln_mul2 = curr2.add(Math::Ln(mul2));
        curr2.rebuild();
        let prev2 = PrevSnapshot::capture(&curr2);

        curr2.union(mul2, zero2);
        curr2.rebuild();

        let (used_size, novel2) = NovelTermCount::build(&curr2, &prev2, ln_mul2, 1)
            .expect("ln(0) is newly extractable at size 2");
        assert_eq!(used_size, 2);
        let hist2 = novel2.novel_histogram(curr2.find(ln_mul2)).unwrap();
        assert_eq!(hist2[&2], BigUint::from(1u32));
        // `ln((* x 0))` (size 4) was pruned and must not be counted.
        assert!(!hist2.contains_key(&4));
    }
}
