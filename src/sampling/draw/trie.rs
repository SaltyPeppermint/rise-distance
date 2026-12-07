use num_bigint::BigUint;
use rand_chacha::ChaCha8Rng;

use crate::utils::HashMap;

/// Mutable cursor threading the trie and RNG through one pre-order draw.
pub struct DrawCursor<'a> {
    sampled: &'a mut SampledTrie,
    state: CursorState,
    rng: &'a mut ChaCha8Rng,
}

impl<'a> DrawCursor<'a> {
    pub const fn new(sampled: &'a mut SampledTrie, rng: &'a mut ChaCha8Rng) -> Self {
        Self {
            sampled,
            state: CursorState::Node(TrieNodeId::ROOT),
            rng,
        }
    }

    pub const fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        self.rng
    }

    pub fn active_rest<'r>(&self, rest_total: Option<&'r BigUint>) -> Option<&'r BigUint> {
        let CursorState::Node(node) = self.state else {
            return None;
        };
        self.sampled
            .has_children(node)
            .then_some(rest_total)
            .flatten()
    }

    pub fn used(&self, key: usize) -> u64 {
        let CursorState::Node(node) = self.state else {
            return 0;
        };
        self.sampled.used(node, key)
    }

    pub fn step(&mut self, key: usize) {
        let key = u32::try_from(key).expect("trie edge key fits in u32");
        self.state = match self.state {
            CursorState::Node(node) => self.sampled.step_node(node, key),
            CursorState::RecordingTail { leaf, start, len } => {
                let next_len = len + 1;
                self.sampled.append_tail(leaf, key, start, next_len);
                CursorState::RecordingTail {
                    leaf,
                    start,
                    len: next_len,
                }
            }
        };
    }
}

/// Path-compressed sparse trie of pre-order derivation paths already sampled
/// for a single `(root, size)` bucket.
///
/// Unvisited subtrees record their remaining decision keys into a flat `u32`
/// arena (`tail_keys`) instead of allocating one `TrieNode` per step, and split
/// lazily only when a later draw enters the same prefix.
#[derive(Debug)]
pub struct SampledTrie {
    nodes: Vec<TrieNode>,
    tail_keys: Vec<u32>,
}

impl SampledTrie {
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            tail_keys: Vec::new(),
        }
    }

    fn has_children(&self, node: TrieNodeId) -> bool {
        match self.nodes[node.0 as usize].children {
            TrieChildren::Empty | TrieChildren::Tail { len: 0, .. } => false,
            TrieChildren::One(..) | TrieChildren::Tail { .. } | TrieChildren::Many(_) => true,
        }
    }

    fn used(&self, node: TrieNodeId, key: usize) -> u64 {
        let Ok(key) = u32::try_from(key) else {
            return 0;
        };
        match &self.nodes[node.0 as usize].children {
            TrieChildren::Empty | TrieChildren::Tail { len: 0, .. } => 0,
            TrieChildren::One(existing_key, child) => {
                if *existing_key == key {
                    self.nodes[child.0 as usize].drawn
                } else {
                    0
                }
            }
            TrieChildren::Tail { start, .. } => u64::from(self.tail_keys[*start as usize] == key),
            TrieChildren::Many(map) => map
                .get(&key)
                .map_or(0, |child| self.nodes[child.0 as usize].drawn),
        }
    }

    fn append_tail(&mut self, leaf: TrieNodeId, key: u32, start: u32, len: u32) {
        self.tail_keys.push(key);
        self.nodes[leaf.0 as usize].children = TrieChildren::Tail { start, len };
    }

    fn alloc_node(&mut self, drawn: u64, children: TrieChildren) -> TrieNodeId {
        let id = TrieNodeId(u32::try_from(self.nodes.len()).expect("trie node count fits in u32"));
        self.nodes.push(TrieNode { drawn, children });
        id
    }

    fn alloc_tail_leaf(&mut self) -> (TrieNodeId, u32) {
        let start = u32::try_from(self.tail_keys.len()).expect("trie tail length fits in u32");
        let leaf = self.alloc_node(1, TrieChildren::Tail { start, len: 0 });
        (leaf, start)
    }

    fn step_node(&mut self, node: TrieNodeId, key: u32) -> CursorState {
        let children = std::mem::take(&mut self.nodes[node.0 as usize].children);
        match children {
            TrieChildren::Empty | TrieChildren::Tail { len: 0, .. } => {
                let (leaf, start) = self.alloc_tail_leaf();
                self.nodes[node.0 as usize].children = TrieChildren::One(key, leaf);
                CursorState::RecordingTail {
                    leaf,
                    start,
                    len: 0,
                }
            }
            TrieChildren::Tail { start, len } => {
                let first_key = self.tail_keys[start as usize];
                let rest = if len > 1 {
                    TrieChildren::Tail {
                        start: start + 1,
                        len: len - 1,
                    }
                } else {
                    TrieChildren::Empty
                };
                if first_key == key {
                    let tail_child = self.alloc_node(2, rest);
                    self.nodes[node.0 as usize].children = TrieChildren::One(first_key, tail_child);
                    CursorState::Node(tail_child)
                } else {
                    let tail_child = self.alloc_node(1, rest);
                    let (leaf, new_start) = self.alloc_tail_leaf();
                    let mut map = HashMap::default();
                    map.insert(first_key, tail_child);
                    map.insert(key, leaf);
                    self.nodes[node.0 as usize].children = TrieChildren::Many(map);
                    CursorState::RecordingTail {
                        leaf,
                        start: new_start,
                        len: 0,
                    }
                }
            }
            TrieChildren::One(existing_key, existing_child) => {
                if existing_key == key {
                    self.nodes[node.0 as usize].children =
                        TrieChildren::One(existing_key, existing_child);
                    self.nodes[existing_child.0 as usize].drawn += 1;
                    CursorState::Node(existing_child)
                } else {
                    let (leaf, start) = self.alloc_tail_leaf();
                    let mut map = HashMap::default();
                    map.insert(existing_key, existing_child);
                    map.insert(key, leaf);
                    self.nodes[node.0 as usize].children = TrieChildren::Many(map);
                    CursorState::RecordingTail {
                        leaf,
                        start,
                        len: 0,
                    }
                }
            }
            TrieChildren::Many(mut map) => {
                if let Some(&existing_child) = map.get(&key) {
                    self.nodes[node.0 as usize].children = TrieChildren::Many(map);
                    self.nodes[existing_child.0 as usize].drawn += 1;
                    CursorState::Node(existing_child)
                } else {
                    let (leaf, start) = self.alloc_tail_leaf();
                    map.insert(key, leaf);
                    self.nodes[node.0 as usize].children = TrieChildren::Many(map);
                    CursorState::RecordingTail {
                        leaf,
                        start,
                        len: 0,
                    }
                }
            }
        }
    }
}

/// Handle into a [`SampledTrie`] arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrieNodeId(u32);

impl TrieNodeId {
    const ROOT: Self = Self(0);
}

#[derive(Clone, Copy, Debug)]
enum CursorState {
    /// Positioned at an explicit trie node.
    Node(TrieNodeId),
    /// Appending the unbranched suffix of a newly created leaf (`drawn == 1`)
    /// directly into `SampledTrie::tail_keys`.
    RecordingTail {
        leaf: TrieNodeId,
        start: u32,
        len: u32,
    },
}

#[derive(Debug, Default)]
struct TrieNode {
    drawn: u64,
    children: TrieChildren,
}

#[derive(Debug, Default)]
enum TrieChildren {
    #[default]
    Empty,
    One(u32, TrieNodeId),
    /// Unbranched suffix of a single prior draw stored in `tail_keys[start..start + len]`.
    Tail {
        start: u32,
        len: u32,
    },
    Many(HashMap<u32, TrieNodeId>),
}

#[cfg(test)]
mod tests {
    use num_bigint::BigUint;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::{DrawCursor, SampledTrie};

    #[test]
    fn compressed_tail_tracks_exact_used_counts_across_splits() {
        let mut trie = SampledTrie::new();
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let one = BigUint::ONE;

        // Draw 1: [10, 20, 30, 40] -> compressed into 1 root + 1 tail leaf.
        {
            let mut cur = DrawCursor::new(&mut trie, &mut rng);
            assert!(cur.active_rest(Some(&one)).is_none());
            for k in [10, 20, 30, 40] {
                assert_eq!(cur.used(k), 0);
                cur.step(k);
                assert!(cur.active_rest(Some(&one)).is_none());
            }
        }
        assert_eq!(trie.nodes.len(), 2);
        assert_eq!(trie.tail_keys, vec![20, 30, 40]);

        // Draw 2: shares [10, 20], diverges to [99, 100].
        {
            let mut cur = DrawCursor::new(&mut trie, &mut rng);
            assert!(cur.active_rest(Some(&one)).is_some());
            assert_eq!(cur.used(10), 1);
            assert_eq!(cur.used(11), 0);
            cur.step(10);

            assert!(cur.active_rest(Some(&one)).is_some());
            assert_eq!(cur.used(20), 1);
            assert_eq!(cur.used(21), 0);
            cur.step(20);

            assert!(cur.active_rest(Some(&one)).is_some());
            assert_eq!(cur.used(30), 1);
            assert_eq!(cur.used(99), 0);
            cur.step(99);

            // Now recording a new tail: active_rest is None and used is 0.
            assert!(cur.active_rest(Some(&one)).is_none());
            assert_eq!(cur.used(100), 0);
            cur.step(100);
        }

        // Draw 3: shares [10, 20, 30], diverges to [41].
        {
            let mut cur = DrawCursor::new(&mut trie, &mut rng);
            assert_eq!(cur.used(10), 2);
            cur.step(10);
            assert_eq!(cur.used(20), 2);
            cur.step(20);
            assert_eq!(cur.used(30), 1);
            assert_eq!(cur.used(99), 1);
            cur.step(30);
            assert_eq!(cur.used(40), 1);
            assert_eq!(cur.used(41), 0);
            cur.step(41);
        }
    }
}
