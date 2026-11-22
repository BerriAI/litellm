//! Pure entitlement and write-class rules (§8.17.4, §8.17.5).

use std::collections::BTreeSet;

use ipnet::IpNet;
use jiff::Timestamp;

use super::feature::{FeatureId, FeatureSet, UnlicensedBehavior};
use super::limits::Limits;
use crate::ids::LicenseId;
use crate::state::license::LicenseState;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LicenseEvaluation {
    pub state: LicenseState,
    pub features: FeatureSet,
    pub limits: Limits,
    pub effective_license: Option<LicenseId>,
    pub t_eval: Timestamp,
    pub expires_at: Option<Timestamp>,
    pub grace_until: Option<Timestamp>,
    pub over_limit_since: Option<Timestamp>,
    pub rollback_detected_at: Option<Timestamp>,
}

impl LicenseEvaluation {
    pub fn community(t_eval: Timestamp) -> LicenseEvaluation {
        LicenseEvaluation {
            state: LicenseState::Community,
            features: FeatureSet::empty(),
            limits: Limits::default(),
            effective_license: None,
            t_eval,
            expires_at: None,
            grace_until: None,
            over_limit_since: None,
            rollback_detected_at: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entitlement {
    Entitled,
    Unlicensed { behavior: UnlicensedBehavior },
}

pub fn entitled(eval: &LicenseEvaluation, f: FeatureId) -> Entitlement {
    let granted = |id: FeatureId| eval.features.contains(id);
    let available = eval.state.controlled_features_available()
        && granted(f)
        && f.requires().is_none_or(granted);
    if available {
        Entitlement::Entitled
    } else {
        Entitlement::Unlicensed {
            behavior: f.behavior(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdpGate {
    pub enabled: bool,
    pub mappings: BTreeSet<String>,
    /// 0 is the highest role.
    pub max_role_rank: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GatedConfig {
    Cidrs(BTreeSet<IpNet>),
    Routes(BTreeSet<String>),
    Mounts(BTreeSet<String>),
    Destinations(BTreeSet<String>),
    /// Names a configuration lists (the prompts a key or team may reference).
    Names(BTreeSet<String>),
    Idp(IdpGate),
    Enabled(bool),
    Count(u64),
    /// Seconds; `None` is unlimited.
    DurationCap(Option<u64>),
    Opaque([u8; 32]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteClass {
    Create,
    Expand,
    Neutral,
    Narrow,
    Disable,
    Delete,
}

impl WriteClass {
    pub fn as_str(self) -> &'static str {
        match self {
            WriteClass::Create => "create",
            WriteClass::Expand => "expand",
            WriteClass::Neutral => "neutral",
            WriteClass::Narrow => "narrow",
            WriteClass::Disable => "disable",
            WriteClass::Delete => "delete",
        }
    }
}

/// Classifies a write for gating. Anything that cannot be proven not to widen the configuration
/// is `Expand` (§8.17.5). The rules depend only on the shape of the config, not on the feature.
pub fn classify_write(
    _f: FeatureId,
    before: Option<&GatedConfig>,
    after: Option<&GatedConfig>,
) -> WriteClass {
    match (before, after) {
        (None, None) => WriteClass::Neutral,
        (None, Some(_)) => WriteClass::Create,
        (Some(_), None) => WriteClass::Delete,
        (Some(before), Some(after)) => classify_change(before, after),
    }
}

fn classify_change(before: &GatedConfig, after: &GatedConfig) -> WriteClass {
    match (before, after) {
        (GatedConfig::Cidrs(b), GatedConfig::Cidrs(a)) => classify_set(b, a),
        (GatedConfig::Routes(b), GatedConfig::Routes(a))
        | (GatedConfig::Mounts(b), GatedConfig::Mounts(a))
        | (GatedConfig::Destinations(b), GatedConfig::Destinations(a))
        | (GatedConfig::Names(b), GatedConfig::Names(a)) => classify_set(b, a),
        (GatedConfig::Idp(b), GatedConfig::Idp(a)) => classify_idp(b, a),
        (GatedConfig::Enabled(b), GatedConfig::Enabled(a)) => match (b, a) {
            (true, false) => WriteClass::Disable,
            (false, true) => WriteClass::Expand,
            _ => WriteClass::Neutral,
        },
        (GatedConfig::Count(b), GatedConfig::Count(a)) => classify_order(a.cmp(b)),
        (GatedConfig::DurationCap(b), GatedConfig::DurationCap(a)) => {
            classify_order(a.unwrap_or(u64::MAX).cmp(&b.unwrap_or(u64::MAX)))
        }
        (GatedConfig::Opaque(b), GatedConfig::Opaque(a)) if b == a => WriteClass::Neutral,
        _ => WriteClass::Expand,
    }
}

fn classify_order(after_vs_before: std::cmp::Ordering) -> WriteClass {
    match after_vs_before {
        std::cmp::Ordering::Greater => WriteClass::Expand,
        std::cmp::Ordering::Less => WriteClass::Narrow,
        std::cmp::Ordering::Equal => WriteClass::Neutral,
    }
}

fn classify_set<T: Ord>(before: &BTreeSet<T>, after: &BTreeSet<T>) -> WriteClass {
    if before == after {
        WriteClass::Neutral
    } else if after.is_subset(before) {
        WriteClass::Narrow
    } else {
        WriteClass::Expand
    }
}

fn classify_idp(before: &IdpGate, after: &IdpGate) -> WriteClass {
    let widens = !after.mappings.is_subset(&before.mappings)
        || after.max_role_rank < before.max_role_rank
        || (!before.enabled && after.enabled);
    if widens {
        return WriteClass::Expand;
    }
    if before.enabled && !after.enabled {
        return WriteClass::Disable;
    }
    if after.mappings.len() < before.mappings.len() || after.max_role_rank > before.max_role_rank {
        WriteClass::Narrow
    } else {
        WriteClass::Neutral
    }
}

/// Create and Expand need a license (L-4: Neutral, Narrow, Disable and Delete are always allowed).
pub fn write_allowed(entitlement: Entitlement, class: WriteClass) -> bool {
    match class {
        WriteClass::Neutral | WriteClass::Narrow | WriteClass::Disable | WriteClass::Delete => true,
        WriteClass::Create | WriteClass::Expand => entitlement == Entitlement::Entitled,
    }
}
