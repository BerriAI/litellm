//! Limiter key names (plan D13), all built by `KeySpace::scoped`, so every key of one scope shares
//! one hash tag and one cluster slot.

use jiff::civil::Date;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::resource::ResourceKind;
use litellm_ports::limits::AuthFailureScope;

use crate::keys::KeySpace;

/// Every key of one limit scope; the hash tag is `{<kind>:<id>}`: `{mg:<group>}` for a model
/// group's own limits and `{<owner kind>_mg:<owner id>:<group>}` for an owner's per-model limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeKeys {
    space: KeySpace,
    tag_kind: String,
    tag_id: String,
    /// `rl:{…}:rpm`, a windowed counter hash.
    pub rpm: String,
    /// `rl:{…}:tpm`, a windowed counter hash.
    pub tpm: String,
    /// `conc:{…}`, the permit ZSET (member = request token, score = expiry ms).
    pub conc: String,
}

impl ScopeKeys {
    pub fn new(space: &KeySpace, scope: &LimitScope) -> ScopeKeys {
        let (tag_kind, tag_id) = match &scope.resource {
            None if scope.kind == ScopeKind::ModelGroup => ("mg".to_owned(), scope.id.clone()),
            None => (scope.kind.as_str().to_owned(), scope.id.clone()),
            Some(resource) => (
                format!("{}_{}", scope.kind.as_str(), resource_tag(resource.kind())),
                format!("{}:{}", scope.id, resource.id()),
            ),
        };
        ScopeKeys {
            rpm: space.scoped("rl", &tag_kind, &tag_id, &["rpm"]),
            tpm: space.scoped("rl", &tag_kind, &tag_id, &["tpm"]),
            conc: space.scoped("conc", &tag_kind, &tag_id, &[]),
            space: space.clone(),
            tag_kind,
            tag_id,
        }
    }

    /// `rl:{…}:tpd:<YYYY-MM-DD>`, the token counter of one UTC day.
    pub fn tpd(&self, day: Date) -> String {
        self.counter(&["tpd", &day.strftime("%Y-%m-%d").to_string()])
    }

    /// `rl:{…}:class:<label>:rpm`, a priority class's requests in this group.
    pub fn class_rpm(&self, class: &str) -> String {
        self.counter(&["class", class, "rpm"])
    }

    /// `rl:{…}:class:<label>:tpm`, a priority class's tokens in this group.
    pub fn class_tpm(&self, class: &str) -> String {
        self.counter(&["class", class, "tpm"])
    }

    fn counter(&self, rest: &[&str]) -> String {
        self.space.scoped("rl", &self.tag_kind, &self.tag_id, rest)
    }
}

fn resource_tag(kind: ResourceKind) -> &'static str {
    match kind {
        ResourceKind::ModelGroup => "mg",
        other => other.as_str(),
    }
}

/// `authfail:{ip:<ip>}`, `authfail_prefix:{prefix:<prefix8>}` (D35) or `eventlog:{ip:<ip>}`, a
/// windowed counter hash.
pub fn auth_failure_key(space: &KeySpace, scope: &AuthFailureScope) -> String {
    match scope {
        AuthFailureScope::Ip(ip) => space.scoped("authfail", "ip", &ip.to_string(), &[]),
        AuthFailureScope::KeyPrefix(prefix) => {
            space.scoped("authfail_prefix", "prefix", &prefix.to_string(), &[])
        }
        AuthFailureScope::EventLoggingIp(ip) => {
            space.scoped("eventlog", "ip", &ip.to_string(), &[])
        }
        AuthFailureScope::PassthroughIp(ip) => space.scoped("ptanon", "ip", &ip.to_string(), &[]),
        AuthFailureScope::SkillsIp(ip) => space.scoped("skillsanon", "ip", &ip.to_string(), &[]),
        AuthFailureScope::AdminPrincipal { principal, class } => {
            let id: String = principal.iter().map(|b| format!("{b:02x}")).collect();
            space.scoped("adminrl", class.name(), &id, &[])
        }
    }
}

/// `iter:{<org>:<session>}`: a session's iteration count, kept apart per organization (D-I1).
pub fn iterations_key(space: &KeySpace, org: OrgId, session: &str) -> String {
    space.scoped("iter", &org.to_string(), session, &[])
}

/// `hs:{deployment:<id>}:fail`: a deployment's upstream failures, a windowed counter hash written
/// by the router (P3) and read as the pressure signal (D39).
pub fn pressure_key(space: &KeySpace, deployment: DeploymentId) -> String {
    space.scoped("hs", "deployment", &deployment.to_string(), &["fail"])
}
