//! Keys the planner orders handlers by. A key is a surface, a record, a hook's own value, a
//! named output `<callback>.<name>` or a shared capability namespace `<kind>:<namespace>`.
//! Keys are numbered at load time by [`KeySpace`], so a [`KeySet`] is a bitset sized to the
//! loaded config instead of a fixed `u64`.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use strum::VariantArray;

use crate::contract::{CapabilityKind, Record, Surface};

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Key {
    Surface {
        surface: Surface,
    },
    Record {
        record: Record,
    },
    HookValue {
        name: String,
    },
    Output {
        callback: String,
        name: String,
    },
    Namespace {
        capability: CapabilityKind,
        namespace: String,
    },
}

impl fmt::Display for Key {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Surface { surface } => formatter.write_str((*surface).into()),
            Self::Record { record } => formatter.write_str((*record).into()),
            Self::HookValue { name } => formatter.write_str(name),
            Self::Output { callback, name } => write!(formatter, "{callback}.{name}"),
            Self::Namespace {
                capability,
                namespace,
            } => {
                write!(
                    formatter,
                    "{}:{namespace}",
                    <&'static str>::from(*capability)
                )
            }
        }
    }
}

/// Numbers every key the loaded manifests mention. Surfaces and records are always numbered
/// first, in contract order, so they keep the same index whatever the config holds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeySpace {
    keys: Vec<Key>,
    index: HashMap<Key, usize>,
}

impl KeySpace {
    pub fn new(seen: impl IntoIterator<Item = Key>) -> Self {
        let builtin = Surface::VARIANTS
            .iter()
            .map(|surface| Key::Surface { surface: *surface })
            .chain(
                Record::VARIANTS
                    .iter()
                    .map(|record| Key::Record { record: *record }),
            );
        builtin.chain(seen).fold(Self::default(), |mut space, key| {
            if !space.index.contains_key(&key) {
                space.index.insert(key.clone(), space.keys.len());
                space.keys.push(key);
            }
            space
        })
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn index_of(&self, key: &Key) -> Option<usize> {
        self.index.get(key).copied()
    }

    pub fn key(&self, index: usize) -> Option<&Key> {
        self.keys.get(index)
    }

    /// The set of `keys`, skipping any this space never numbered.
    pub fn set<K: Borrow<Key>>(&self, keys: impl IntoIterator<Item = K>) -> KeySet {
        keys.into_iter()
            .filter_map(|key| self.index_of(key.borrow()))
            .collect()
    }
}

/// A set of [`KeySpace`] indexes. The last word is never zero, so equal sets compare equal.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KeySet {
    words: Vec<u64>,
}

impl KeySet {
    pub fn all(space: &KeySpace) -> Self {
        (0..space.len()).collect()
    }

    pub fn insert(&mut self, index: usize) {
        let word = index / 64;
        if self.words.len() <= word {
            self.words.resize(word + 1, 0);
        }
        self.words[word] |= 1 << (index % 64);
    }

    pub fn contains(&self, index: usize) -> bool {
        self.words
            .get(index / 64)
            .is_some_and(|word| word & (1 << (index % 64)) != 0)
    }

    pub fn intersects(&self, other: &Self) -> bool {
        self.words
            .iter()
            .zip(&other.words)
            .any(|(left, right)| left & right != 0)
    }

    pub fn union(&self, other: &Self) -> Self {
        let (long, short) = if self.words.len() >= other.words.len() {
            (self, other)
        } else {
            (other, self)
        };
        let words = long
            .words
            .iter()
            .enumerate()
            .map(|(at, word)| word | short.words.get(at).copied().unwrap_or(0))
            .collect();
        Self { words }
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(at, word)| {
            (0..64)
                .filter(move |bit| word & (1 << bit) != 0)
                .map(move |bit| at * 64 + bit)
        })
    }
}

impl FromIterator<usize> for KeySet {
    fn from_iter<I: IntoIterator<Item = usize>>(indexes: I) -> Self {
        indexes.into_iter().fold(Self::default(), |mut set, index| {
            set.insert(index);
            set
        })
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn output(callback: &str, name: &str) -> Key {
        Key::Output {
            callback: callback.to_owned(),
            name: name.to_owned(),
        }
    }

    #[rstest]
    fn builtin_keys_keep_their_index_whatever_the_config_mentions() {
        let empty = KeySpace::new([]);
        let loaded = KeySpace::new([output("budgets", "reservation")]);
        let messages = Key::Surface {
            surface: Surface::RequestMessages,
        };
        let error = Key::Record {
            record: Record::Error,
        };
        assert_eq!(empty.index_of(&messages), loaded.index_of(&messages));
        assert_eq!(empty.index_of(&error), loaded.index_of(&error));
        assert_eq!(loaded.len(), empty.len() + 1);
    }

    #[rstest]
    fn a_key_mentioned_twice_is_numbered_once() {
        let space = KeySpace::new([output("a", "x"), output("b", "x"), output("a", "x")]);
        let first = space.index_of(&output("a", "x"));
        assert!(first.is_some());
        assert_ne!(first, space.index_of(&output("b", "x")));
        assert_eq!(
            space.len(),
            Surface::VARIANTS.len() + Record::VARIANTS.len() + 2
        );
    }

    #[rstest]
    #[case::surface(Key::Surface { surface: Surface::RequestMessages }, "request.messages")]
    #[case::record(Key::Record { record: Record::Error }, "error")]
    #[case::hook_value(Key::HookValue { name: "stream_chunk".to_owned() }, "stream_chunk")]
    #[case::output(output("budgets", "reservation"), "budgets.reservation")]
    #[case::namespace(
        Key::Namespace { capability: CapabilityKind::Counters, namespace: "team_daily".to_owned() },
        "counters:team_daily"
    )]
    fn key_display_uses_the_public_spelling(#[case] key: Key, #[case] expected: &str) {
        assert_eq!(key.to_string(), expected);
    }

    #[rstest]
    #[case::same_word(&[1, 3], &[3], true)]
    #[case::disjoint(&[1], &[2], false)]
    #[case::past_first_word(&[1, 130], &[130], true)]
    #[case::other_longer(&[1], &[2, 200], false)]
    #[case::empty(&[], &[2], false)]
    fn intersects_reports_a_shared_index(
        #[case] left: &[usize],
        #[case] right: &[usize],
        #[case] expected: bool,
    ) {
        let left: KeySet = left.iter().copied().collect();
        let right: KeySet = right.iter().copied().collect();
        assert_eq!(left.intersects(&right), expected);
        assert_eq!(right.intersects(&left), expected);
    }

    #[rstest]
    fn union_holds_both_sides_and_compares_equal_to_the_same_set_built_directly() {
        let left: KeySet = [1, 70].into_iter().collect();
        let right: KeySet = [2, 200].into_iter().collect();
        let both = left.union(&right);
        assert_eq!(both, [1, 2, 70, 200].into_iter().collect());
        assert_eq!(both.iter().collect::<Vec<_>>(), vec![1, 2, 70, 200]);
        assert!(both.contains(200));
        assert!(!both.contains(3));
        assert!(!both.contains(500));
    }

    #[rstest]
    fn all_contains_every_numbered_key_and_nothing_past_it() {
        let space = KeySpace::new([output("a", "x")]);
        let all = KeySet::all(&space);
        assert_eq!(all.iter().count(), space.len());
        assert!(all.contains(space.len() - 1));
        assert!(!all.contains(space.len()));
        assert!(KeySet::default().is_empty());
        assert!(!all.is_empty());
    }
}
