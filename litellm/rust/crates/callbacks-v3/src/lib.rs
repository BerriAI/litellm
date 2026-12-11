//! Custom callbacks v3: the contract (surfaces, records, hooks), manifests and the planner that
//! orders a hook's handlers into stages. Python reaches the planner through `python-bridge`.

mod contract;
mod key;
mod manifest;
mod planner;

pub use contract::{
    Activation, CapabilityKind, FailPolicy, Hook, HookValue, LifecycleKind, OutcomeKind, Record,
    Surface, V2Hook,
};
pub use key::{Key, KeySet, KeySpace};
pub use manifest::{
    CapabilityDecl, Grant, Grants, Manifest, ManifestError, OutputDecl, Selection, Subscription,
};
pub use planner::{HookPlan, PlanEntry, plan_hook};
