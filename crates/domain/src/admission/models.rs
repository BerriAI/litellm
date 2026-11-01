//! Model-group name resolution (design §6.3; plan D20). Steps ① team alias, ② the caller
//! organization's private name or alias, ③ a granted global name or alias; wildcard groups and
//! access-group names extend this function in P3/P10.

use std::collections::BTreeMap;

use crate::ids::{ModelGroupId, OrgId};

/// A model group visible to name resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCandidate {
    pub id: ModelGroupId,
    /// `None` for a global group.
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub aliases: Vec<String>,
    /// A global group is visible only when granted to the caller (§6.3).
    pub granted: bool,
}

pub fn resolve_model_group(
    requested: &str,
    team_aliases: &BTreeMap<String, ModelGroupId>,
    caller_org: OrgId,
    candidates: &[ModelCandidate],
) -> Option<ModelGroupId> {
    if let Some(id) = team_aliases.get(requested) {
        return Some(*id);
    }
    let private = |c: &ModelCandidate| c.owner_org == Some(caller_org);
    let granted_global = |c: &ModelCandidate| c.owner_org.is_none() && c.granted;
    match_tier(requested, candidates, private)
        .or_else(|| match_tier(requested, candidates, granted_global))
}

/// Within one tier an exact name beats an alias; ties go to the earlier candidate.
fn match_tier(
    requested: &str,
    candidates: &[ModelCandidate],
    in_tier: impl Fn(&ModelCandidate) -> bool,
) -> Option<ModelGroupId> {
    let mut tier = candidates.iter().filter(|c| in_tier(c));
    let by_name = tier.clone().find(|c| c.name == requested);
    let by_alias = || tier.find(|c| c.aliases.iter().any(|a| a == requested));
    by_name.or_else(by_alias).map(|c| c.id)
}
