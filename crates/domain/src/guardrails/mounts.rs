//! Mount resolution (§8.20.3) and execution ordering (§8.20.2): pure functions, so that a
//! preview and the real request resolve to the same set.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use super::verdict::Verdict;
use crate::ids::{GuardrailId, ModelGroupId};
use crate::platform::limits::MAX_REQUEST_POLICIES;
use crate::platform::policy::wire::valid_policy_name;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MountSource {
    DefaultOn,
    Enforced,
    Org,
    Team,
    Project,
    Key,
    ModelGroup,
    Deployment,
    Request,
    Policy,
}

persisted_names!(MountSource, as_str, {
    DefaultOn => "default_on",
    Enforced => "enforced",
    Org => "org",
    Team => "team",
    Project => "project",
    Key => "key",
    ModelGroup => "model_group",
    Deployment => "deployment",
    Request => "request",
    Policy => "policy",
});

impl MountSource {
    pub const ALL: [MountSource; 10] = [
        MountSource::DefaultOn,
        MountSource::Enforced,
        MountSource::Org,
        MountSource::Team,
        MountSource::Project,
        MountSource::Key,
        MountSource::ModelGroup,
        MountSource::Deployment,
        MountSource::Request,
        MountSource::Policy,
    ];

    /// Global -> org -> team -> project -> key -> model group -> request.
    fn level(self) -> u8 {
        match self {
            MountSource::DefaultOn | MountSource::Enforced | MountSource::Policy => 0,
            MountSource::Org => 1,
            MountSource::Team => 2,
            MountSource::Project => 3,
            MountSource::Key => 4,
            MountSource::ModelGroup | MountSource::Deployment => 5,
            MountSource::Request => 6,
        }
    }

    fn removable_by_opt_out(self) -> bool {
        self == MountSource::DefaultOn
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MountCandidate {
    pub guardrail: GuardrailId,
    pub source: MountSource,
    pub priority: i32,
    pub run_in_parallel: bool,
    pub scan_raw_request: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MountCandidates {
    pub items: Vec<MountCandidate>,
}

/// Opt-outs come from the management plane (key and team metadata) only. A request body
/// has no way to reach this struct, so a request can add guardrails but never remove one.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResolveOptions {
    pub disable_global: bool,
    pub opted_out: BTreeSet<GuardrailId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenMember {
    pub guardrail: GuardrailId,
    pub sources: Vec<MountSource>,
    pub priority: i32,
    pub run_in_parallel: bool,
    pub scan_raw_request: bool,
}

impl FrozenMember {
    fn is_policy_member(&self) -> bool {
        self.sources.contains(&MountSource::Policy)
    }

    fn level(&self) -> u8 {
        self.sources.iter().map(|s| s.level()).min().unwrap_or(0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FrozenGuardrailSet {
    members: Vec<FrozenMember>,
}

impl FrozenGuardrailSet {
    pub fn members(&self) -> &[FrozenMember] {
        &self.members
    }

    /// The members `keep` accepts, in their order.
    pub fn filtered(&self, keep: impl Fn(&FrozenMember) -> bool) -> FrozenGuardrailSet {
        FrozenGuardrailSet {
            members: self.members.iter().filter(|m| keep(m)).cloned().collect(),
        }
    }

    /// A set of one member, for the plugin that runs one mounted instance.
    pub fn single(member: FrozenMember) -> FrozenGuardrailSet {
        FrozenGuardrailSet {
            members: vec![member],
        }
    }
}

/// An opt-out only removes the `DefaultOn` source of a guardrail. `Enforced`, `Policy` and
/// every explicit attachment survive it, and a guardrail with no remaining source is gone.
/// The result is ordered: policy-engine members first, then by `priority`, then by mount
/// level, then by id, so equal inputs always give the same order.
pub fn resolve(cands: &MountCandidates, opts: &ResolveOptions) -> FrozenGuardrailSet {
    let mut grouped: BTreeMap<GuardrailId, Vec<&MountCandidate>> = BTreeMap::new();
    for c in &cands.items {
        let opted_out = c.source.removable_by_opt_out()
            && (opts.disable_global || opts.opted_out.contains(&c.guardrail));
        if !opted_out {
            grouped.entry(c.guardrail).or_default().push(c);
        }
    }
    let mut members: Vec<FrozenMember> = grouped
        .into_iter()
        .map(|(guardrail, group)| {
            let sources: BTreeSet<MountSource> = group.iter().map(|c| c.source).collect();
            let mut sources: Vec<MountSource> = sources.into_iter().collect();
            sources.sort_by_key(|s| (s.level(), *s));
            FrozenMember {
                guardrail,
                sources,
                priority: group.iter().map(|c| c.priority).min().unwrap_or_default(),
                run_in_parallel: group.iter().all(|c| c.run_in_parallel),
                scan_raw_request: group.iter().any(|c| c.scan_raw_request),
            }
        })
        .collect();
    members.sort_by_key(|m| (!m.is_policy_member(), m.priority, m.level(), m.guardrail));
    FrozenGuardrailSet { members }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Execution<'a> {
    pub serial: Vec<&'a FrozenMember>,
    pub parallel: Vec<&'a FrozenMember>,
    pub raw_snapshot: Vec<&'a FrozenMember>,
}

/// Serial members run first in set order, `run_in_parallel` ones concurrently after them,
/// and `scan_raw_request` ones see the snapshot taken before any guardrail ran (their edits
/// are discarded), so they belong to neither of the other groups.
pub fn order(set: &FrozenGuardrailSet) -> Execution<'_> {
    let mut exec = Execution {
        serial: Vec::new(),
        parallel: Vec::new(),
        raw_snapshot: Vec::new(),
    };
    for m in &set.members {
        if m.scan_raw_request {
            exec.raw_snapshot.push(m);
        } else if m.run_in_parallel {
            exec.parallel.push(m);
        } else {
            exec.serial.push(m);
        }
    }
    exec
}

/// Several guardrails may ask to reroute; only the first in execution order counts.
pub fn first_route(verdicts: &[Verdict]) -> Option<&ModelGroupId> {
    verdicts.iter().find_map(|v| match v {
        Verdict::Route(target) => Some(target),
        _ => None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeamGuardrailFlags {
    pub allow_request_modification: bool,
}

/// Which guardrail-controlling fields the request body carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RequestGuardrailFields {
    pub guardrails: bool,
    pub policies: bool,
    pub disable_global_guardrails: bool,
    pub opted_out_global_guardrails: bool,
}

/// One entry of the request body's `guardrails` field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestedGuardrail {
    pub name: String,
    pub extra_body: Option<Map<String, Value>>,
}

/// What a request body asks of the guardrails: the instances it names and which of the
/// guardrail-controlling fields it carries. The fields never reach the upstream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestGuardrails {
    pub fields: RequestGuardrailFields,
    pub requested: Vec<RequestedGuardrail>,
    /// The policy names and `policy_<uuid>` versions the request names (§8.23.2).
    pub policies: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the `guardrails` or `policies` field of the request is malformed")]
pub struct MalformedGuardrails;

fn policy_entries(value: Option<Value>) -> Result<Vec<String>, MalformedGuardrails> {
    let entries = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(entries)) => entries,
        Some(entry) => vec![entry],
    };
    if entries.len() > MAX_REQUEST_POLICIES {
        return Err(MalformedGuardrails);
    }
    entries
        .into_iter()
        .map(|entry| match entry {
            Value::String(name) if valid_policy_name(&name) => Ok(name),
            _ => Err(MalformedGuardrails),
        })
        .collect()
}

fn meaningful(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
        Value::Number(_) => true,
    }
}

fn requested_entry(
    entry: Value,
    out: &mut Vec<RequestedGuardrail>,
) -> Result<(), MalformedGuardrails> {
    match entry {
        Value::String(name) if !name.is_empty() => out.push(RequestedGuardrail {
            name,
            extra_body: None,
        }),
        Value::Object(named) => {
            for (name, params) in named {
                let extra_body = match params {
                    Value::Null => None,
                    Value::Object(mut params) => match params.remove("extra_body") {
                        None | Some(Value::Null) => None,
                        Some(Value::Object(body)) => Some(body),
                        Some(_) => return Err(MalformedGuardrails),
                    },
                    _ => return Err(MalformedGuardrails),
                };
                out.push(RequestedGuardrail { name, extra_body });
            }
        }
        _ => return Err(MalformedGuardrails),
    }
    Ok(())
}

impl RequestGuardrails {
    /// Removes `guardrails`, `policies`, `guardrail_config`, `disable_global_guardrails` and
    /// `opted_out_global_guardrails` from a request body. `guardrail_config` (the legacy
    /// per-request guardrail configuration) carries no meaning from a request and never reaches
    /// the upstream (A.3.13.5). The policy names are kept for the
    /// policy engine (§8.23), and the two opt-out fields carry no meaning from a request
    /// (§8.20.3), so only their presence is kept for the modification permission.
    pub fn take_from(
        body: &mut Map<String, Value>,
    ) -> Result<RequestGuardrails, MalformedGuardrails> {
        let policies = policy_entries(body.remove("policies"))?;
        let named = body.remove("guardrails");
        body.remove("guardrail_config");
        let mut requested = Vec::new();
        match named {
            None | Some(Value::Null) => {}
            Some(Value::Array(entries)) => {
                for entry in entries {
                    requested_entry(entry, &mut requested)?;
                }
            }
            Some(entry) => requested_entry(entry, &mut requested)?,
        }
        let mut present = |key: &str| body.remove(key).is_some_and(|value| meaningful(&value));
        Ok(RequestGuardrails {
            fields: RequestGuardrailFields {
                guardrails: !requested.is_empty(),
                policies: !policies.is_empty(),
                disable_global_guardrails: present("disable_global_guardrails"),
                opted_out_global_guardrails: present("opted_out_global_guardrails"),
            },
            requested,
            policies,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("request may not modify guardrails: {fields:?}")]
pub struct ModifyForbidden {
    pub fields: Vec<&'static str>,
}

impl ModifyForbidden {
    pub const STATUS: u16 = 403;
    pub const CODE: &'static str = "guardrail_modification_forbidden";
}

pub fn may_modify(
    team: &TeamGuardrailFlags,
    req: &RequestGuardrailFields,
) -> Result<(), ModifyForbidden> {
    if team.allow_request_modification {
        return Ok(());
    }
    let fields: Vec<&'static str> = [
        (req.guardrails, "guardrails"),
        (req.policies, "policies"),
        (req.disable_global_guardrails, "disable_global_guardrails"),
        (
            req.opted_out_global_guardrails,
            "opted_out_global_guardrails",
        ),
    ]
    .into_iter()
    .filter_map(|(present, name)| present.then_some(name))
    .collect();
    if fields.is_empty() {
        Ok(())
    } else {
        Err(ModifyForbidden { fields })
    }
}

/// Only an `Active` instance mounts anywhere; a submitted or refused one is invisible to
/// every resolution, including a request that names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceStatus {
    Active,
    PendingReview,
    Rejected,
}

persisted_names!(InstanceStatus, as_str, {
    Active => "active",
    PendingReview => "pending_review",
    Rejected => "rejected",
});
