//! Orders one hook's handlers into stages.

use serde::{Deserialize, Serialize};

use crate::key::KeySet;

/// One subscription resolved against the loaded [`crate::KeySpace`]. `position` is the
/// callback's place in config order, which breaks ties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanEntry {
    pub position: usize,
    pub reads: Option<KeySet>,
    pub writes: KeySet,
    pub namespaces: KeySet,
    pub may_abort: bool,
    pub parallel: bool,
    pub awaited: bool,
}

/// Entry positions by stage. `writer_stages` run first in order, then `validators` together,
/// then `awaited`, and `off_path` runs after the response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookPlan {
    pub writer_stages: Vec<Vec<usize>>,
    pub validators: Vec<usize>,
    pub awaited: Vec<usize>,
    pub off_path: Vec<usize>,
}

pub fn plan_hook(_entries: &[PlanEntry]) -> HookPlan {
    HookPlan::default()
}
