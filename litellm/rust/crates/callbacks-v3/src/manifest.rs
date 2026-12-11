//! A callback's manifest: its subscriptions, named outputs, capabilities and selection.

use serde::{Deserialize, Serialize};

use crate::contract::{Activation, CapabilityKind, FailPolicy, Hook};
use crate::key::Key;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subscription {
    pub hook: Hook,
    pub handler: String,
    /// `None` reads every surface lazily and is planned as reading everything.
    pub reads: Option<Vec<Key>>,
    pub writes: Vec<Key>,
    pub may_abort: bool,
    pub parallel: bool,
    pub awaited: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputDecl {
    pub name: String,
    pub type_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityDecl {
    pub kind: CapabilityKind,
    pub name: String,
    /// Defaults to the callback's name for namespaced kinds.
    pub namespace: Option<String>,
    pub fail_policy: FailPolicy,
    pub deadline_ms: u32,
    pub hosts: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Selection {
    pub name: String,
    pub activation: Activation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub selection: Selection,
    pub subscriptions: Vec<Subscription>,
    pub outputs: Vec<OutputDecl>,
    pub capabilities: Vec<CapabilityDecl>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grant {
    pub callback: String,
    pub kind: CapabilityKind,
    pub namespace: Option<String>,
}

/// The capabilities config grants, by callback.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grants {
    pub granted: Vec<Grant>,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ManifestError {}
