//! Model-group name resolution (design §6.3, §8.4.2.2; plan D20). Steps ① team alias, ② the
//! caller organization's private name or alias, ③ a granted global name or alias, ④ the
//! organization's private wildcard groups, ⑤ granted global wildcard groups; access-group names
//! extend this function in P10.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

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
    /// `false` for a group whose stored settings do not load (E-T9-1).
    pub available: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Discover {
    #[default]
    Catalog,
    ProviderApi,
    Both,
}

/// `allow`/`deny` match the captured model: a trailing `*` matches by prefix, an entry without
/// one names a single model. An empty `allow` admits every model. A wildcard group serves a model
/// only when the catalog, or a deployment's own price, prices it (§8.4.2.2): an unpriced model is
/// never served (user ruling 2026-12-06, which removed `unknown_model_policy: allow_unpriced`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(try_from = "WildcardPolicyDocument")]
pub struct WildcardPolicy {
    pub allow: Vec<String>,
    pub deny: Vec<String>,
    pub discover: Discover,
}

/// A wildcard policy as it is written. `unknown_model_policy` is accepted only as `catalog_only`,
/// the one behaviour there is, so a stored or configured document that names it still loads.
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct WildcardPolicyDocument {
    allow: Vec<String>,
    deny: Vec<String>,
    unknown_model_policy: Option<String>,
    discover: Discover,
}

const CATALOG_ONLY: &str = "catalog_only";
const ALLOW_UNPRICED: &str = "allow_unpriced";

/// A wildcard policy document that cannot be loaded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WildcardPolicyError {
    #[error(
        "`unknown_model_policy: allow_unpriced` was removed: an unpriced model is refused at admission under every scope; give the deployment a custom price, or price a free model at an explicit 0.0"
    )]
    AllowUnpricedRemoved,
    #[error("unknown `unknown_model_policy` value `{0}`: the only value is `catalog_only`")]
    UnknownModelPolicy(String),
}

impl TryFrom<WildcardPolicyDocument> for WildcardPolicy {
    type Error = WildcardPolicyError;

    fn try_from(document: WildcardPolicyDocument) -> Result<WildcardPolicy, WildcardPolicyError> {
        match document.unknown_model_policy.as_deref() {
            None | Some(CATALOG_ONLY) => Ok(WildcardPolicy {
                allow: document.allow,
                deny: document.deny,
                discover: document.discover,
            }),
            Some(ALLOW_UNPRICED) => Err(WildcardPolicyError::AllowUnpricedRemoved),
            Some(other) => Err(WildcardPolicyError::UnknownModelPolicy(other.to_owned())),
        }
    }
}

/// A wildcard model group visible to name resolution; `pattern` is its name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WildcardCandidate {
    pub id: ModelGroupId,
    pub owner_org: Option<OrgId>,
    pub pattern: String,
    pub granted: bool,
    /// `false` for a group whose stored settings do not load (E-T9-1); `policy` is then unused.
    pub available: bool,
    pub policy: WildcardPolicy,
}

/// `captured` is the part of the requested name matched by a wildcard group's `*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    pub group: ModelGroupId,
    pub captured: Option<String>,
}

/// `model_groups.kind` (§8.4.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelGroupKind {
    Exact,
    Wildcard,
    SmartRouter,
}

persisted_names!(ModelGroupKind, name, {
    Exact => "exact",
    Wildcard => "wildcard",
    SmartRouter => "smart_router",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PatternError {
    #[error("a wildcard pattern must end with `*`")]
    MissingTrailingStar,
    #[error("`*` is only allowed once, at the end of the pattern")]
    InteriorStar,
    #[error("an exact model group name must not contain `*`")]
    StarInExactName,
    #[error("an allow or deny entry must not be empty")]
    EmptyEntry,
}

pub fn validate_pattern(p: &str) -> Result<(), PatternError> {
    match p.strip_suffix('*') {
        Some(prefix) if !prefix.contains('*') => Ok(()),
        _ if p.contains('*') => Err(PatternError::InteriorStar),
        _ => Err(PatternError::MissingTrailingStar),
    }
}

/// A wildcard group's name is its pattern; an exact name never contains `*`, so `*` in a name
/// tells the two kinds apart.
pub fn validate_group_name(kind: ModelGroupKind, name: &str) -> Result<(), PatternError> {
    match kind {
        ModelGroupKind::Wildcard => validate_pattern(name),
        ModelGroupKind::Exact | ModelGroupKind::SmartRouter if names_wildcard_group(name) => {
            Err(PatternError::StarInExactName)
        }
        ModelGroupKind::Exact | ModelGroupKind::SmartRouter => Ok(()),
    }
}

/// Whether `name` can only be a wildcard group's name. A team alias must target an exact group
/// (§8.4.2.2 ①, E-T7-1 ⑥), so a target for which this holds is rejected.
pub fn names_wildcard_group(name: &str) -> bool {
    name.contains('*')
}

/// Two patterns of one tier with the same literal prefix would tie on every name they match,
/// so configuration writes reject the pair.
pub fn conflicting_patterns(a: &str, b: &str) -> bool {
    literal_prefix(a) == literal_prefix(b)
}

fn literal_prefix(p: &str) -> &str {
    p.strip_suffix('*').unwrap_or(p)
}

/// Steps ②/④ see the caller organization's private groups, ③/⑤ the granted global ones.
#[derive(Clone, Copy)]
enum Tier {
    Private,
    GrantedGlobal,
}

impl Tier {
    fn admits(self, caller_org: OrgId, owner_org: Option<OrgId>, granted: bool) -> bool {
        match self {
            Tier::Private => owner_org == Some(caller_org),
            Tier::GrantedGlobal => owner_org.is_none() && granted,
        }
    }
}

/// The outcome of name resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    Resolved(ResolvedModel),
    /// The first hit is a group whose stored settings do not load (E-T9-1): resolution stops
    /// there and the request fails with 503, never falling through to another group of the name.
    Unavailable(ModelGroupId),
    NotFound,
}

impl Resolution {
    /// The group the name refers to, available or not.
    pub fn group(&self) -> Option<ModelGroupId> {
        match self {
            Resolution::Resolved(r) => Some(r.group),
            Resolution::Unavailable(id) => Some(*id),
            Resolution::NotFound => None,
        }
    }
}

/// The prefix of a model name that addresses a model through the agent model resolver
/// (`litellm_agent/<model>`, A.3.1 `litellm_agent`).
pub const LITELLM_AGENT_PREFIX: &str = "litellm_agent/";

/// The model name a request asks for once the resolver's prefix is removed (design A.3.1). Only one
/// leading prefix goes: the legacy resolver replaced the first occurrence anywhere in the name, so
/// `x/litellm_agent/y` became `x/y`; here such a name stays as written and resolves to nothing.
/// The result is resolved and authorized like any other requested name, never granted by the prefix.
pub fn strip_agent_model_prefix(requested: &str) -> &str {
    requested
        .strip_prefix(LITELLM_AGENT_PREFIX)
        .unwrap_or(requested)
}

/// Whether a requested `model` lists several models (design A.3.13.1 "`model` 逗号分隔", refused):
/// a comma-separated name is never fanned out and never one group, so it names no group in any
/// tier and a wildcard's `*` never captures it.
pub fn names_several_models(requested: &str) -> bool {
    requested.contains(',')
}

pub fn resolve_model_group(
    requested: &str,
    team_aliases: &BTreeMap<String, ModelGroupId>,
    caller_org: OrgId,
    candidates: &[ModelCandidate],
    wildcards: &[WildcardCandidate],
) -> Resolution {
    if names_several_models(requested) {
        return Resolution::NotFound;
    }
    let visible = |tier: Tier, c: &ModelCandidate| tier.admits(caller_org, c.owner_org, c.granted);
    let exact = |c: &ModelCandidate| {
        if c.available {
            Resolution::Resolved(ResolvedModel {
                group: c.id,
                captured: None,
            })
        } else {
            Resolution::Unavailable(c.id)
        }
    };
    if let Some(id) = team_aliases.get(requested) {
        // An alias is team configuration, but its target may be stale or foreign: it counts only
        // when the caller can see it (same predicates as ② and ③), and a miss does not fall
        // through to them.
        return candidates
            .iter()
            .find(|c| c.id == *id && (visible(Tier::Private, c) || visible(Tier::GrantedGlobal, c)))
            .map_or(Resolution::NotFound, exact);
    }
    let exact_tier = |tier| match_tier(requested, candidates, |c| visible(tier, c)).map(exact);
    let wildcard_tier = |tier: Tier| {
        match_wildcard_tier(requested, wildcards, |w| {
            tier.admits(caller_org, w.owner_org, w.granted)
        })
    };
    exact_tier(Tier::Private)
        .or_else(|| exact_tier(Tier::GrantedGlobal))
        .or_else(|| wildcard_tier(Tier::Private))
        .or_else(|| wildcard_tier(Tier::GrantedGlobal))
        .unwrap_or(Resolution::NotFound)
}

/// Within one tier an exact name beats an alias; ties go to the earlier candidate.
fn match_tier<'a>(
    requested: &str,
    candidates: &'a [ModelCandidate],
    in_tier: impl Fn(&ModelCandidate) -> bool,
) -> Option<&'a ModelCandidate> {
    let mut tier = candidates.iter().filter(|c| in_tier(c));
    let by_name = tier.clone().find(|c| c.name == requested);
    let by_alias = || tier.find(|c| c.aliases.iter().any(|a| a == requested));
    by_name.or_else(by_alias)
}

/// `None`: no pattern of the tier matches. Otherwise resolution stops at the longest-prefix
/// match (the earlier one on a tie), even when it is unavailable or excludes the captured model.
fn match_wildcard_tier(
    requested: &str,
    wildcards: &[WildcardCandidate],
    in_tier: impl Fn(&WildcardCandidate) -> bool,
) -> Option<Resolution> {
    let (winner, captured) = wildcards
        .iter()
        .filter(|w| in_tier(w))
        .filter_map(|w| capture(&w.pattern, requested).map(|captured| (w, captured)))
        .min_by_key(|(w, _)| std::cmp::Reverse(w.pattern.len()))?;
    Some(if !winner.available {
        Resolution::Unavailable(winner.id)
    } else if winner.policy.admits(captured) {
        Resolution::Resolved(ResolvedModel {
            group: winner.id,
            captured: Some(captured.to_owned()),
        })
    } else {
        Resolution::NotFound
    })
}

/// The non-empty remainder after a pattern's literal prefix; a pattern without its trailing `*`
/// matches nothing.
fn capture<'a>(pattern: &str, requested: &'a str) -> Option<&'a str> {
    let prefix = pattern.strip_suffix('*')?;
    requested
        .strip_prefix(prefix)
        .filter(|captured| !captured.is_empty())
}

impl WildcardPolicy {
    /// Every entry is a model name or a pattern with a single trailing `*` (E-T7-1 ⑥): an entry
    /// such as `gpt-*-mini` is rejected rather than matched as a literal name.
    pub fn validate(&self) -> Result<(), PatternError> {
        self.allow.iter().chain(&self.deny).try_for_each(|entry| {
            if entry.is_empty() {
                Err(PatternError::EmptyEntry)
            } else if entry.contains('*') {
                validate_pattern(entry)
            } else {
                Ok(())
            }
        })
    }

    /// Whether `model` passes `allow` and is not in `deny`.
    pub fn admits(&self, model: &str) -> bool {
        let listed = |list: &[String]| list.iter().any(|p| entry_matches(p, model));
        (self.allow.is_empty() || listed(&self.allow)) && !listed(&self.deny)
    }
}

fn entry_matches(entry: &str, model: &str) -> bool {
    entry
        .strip_suffix('*')
        .map_or(entry == model, |prefix| model.starts_with(prefix))
}
