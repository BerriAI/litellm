//! Keys the planner orders handlers by. A key is a surface, a record, a hook's own value, a
//! named output `<callback>.<name>` or a shared capability namespace `<kind>:<namespace>`.
//! Keys are numbered at load time by [`KeySpace`], so a [`KeySet`] is a bitset sized to the
//! loaded config instead of a fixed `u64`.

use serde::{Deserialize, Serialize};

use crate::contract::{CapabilityKind, Record, Surface};

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Key {
    Surface { surface: Surface },
    Record { record: Record },
    HookValue { name: String },
    Output { callback: String, name: String },
    Namespace { capability: CapabilityKind, namespace: String },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeySpace {
    keys: Vec<Key>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KeySet {
    words: Vec<u64>,
}
