//! Sandbox profiles (design §8.23.6): the resources, network and price a harness session runs
//! under, and the derivation by which an organization narrows a profile it was granted. A derived
//! profile can only tighten: no limit above the parent's, no harness the parent does not allow, no
//! egress target the parent does not cover, no other image and no lower price.

use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr};
use std::str::FromStr;
use std::time::Duration;

use ipnet::Ipv4Net;
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};

use super::harness::Harness;
use crate::mcp::stdio::{EgressTarget, egress_allowed};
use crate::net::is_internal_ip;

pub const MAX_EGRESS_RULES: usize = 64;
const MIN_CIDR_PREFIX: u8 = 8;
const MAX_NAME_LEN: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EgressInvalid {
    #[error("egress_policy is not a valid policy")]
    Shape,
    #[error("an allowlist needs at least one and at most 64 targets")]
    RuleCount,
    #[error("an egress target is not reachable from a sandbox")]
    TargetNotAllowed,
    #[error("an egress CIDR must be IPv4 with a prefix of at least 8")]
    CidrShape,
    #[error("an egress CIDR reaches a private, metadata or cluster range")]
    CidrInternal,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProfileInvalid {
    #[error("the profile name must match [a-z0-9][a-z0-9_.-]{{0,63}}")]
    BadName,
    #[error("backend must be one of kubernetes, docker, e2b and opensandbox")]
    BadBackend,
    #[error("image must be `sha256:` and 64 lowercase hex digits")]
    BadDigest,
    #[error("this backend runs a registered image")]
    MissingImage,
    #[error("`{0}` must be greater than 0")]
    ZeroLimit(&'static str),
    #[error("max_turn_seconds cannot exceed max_session_seconds")]
    TurnLongerThanSession,
    #[error("max_session_seconds cannot exceed the harness session_ttl of {ttl_secs} seconds")]
    SessionLongerThanTtl { ttl_secs: u64 },
    #[error("a price cannot be negative")]
    NegativePrice,
    #[error("an allowed harness is not known")]
    BadHarness,
    #[error(transparent)]
    Egress(#[from] EgressInvalid),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DeriveError {
    #[error("`{0}` is above the parent profile's limit")]
    Exceeds(&'static str),
    #[error("a derived profile cannot allow a harness the parent does not")]
    HarnessNotSubset,
    #[error("a derived profile cannot reach a target the parent's egress does not cover")]
    EgressNotSubset,
    #[error("a derived profile keeps the image of its parent")]
    ImageChanged,
    #[error("a derived profile keeps the backend of its parent")]
    BackendChanged,
    #[error("a derived profile cannot be cheaper than its parent")]
    PriceLowered,
    #[error(transparent)]
    Invalid(#[from] ProfileInvalid),
}

pub fn valid_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    let first_ok = bytes
        .next()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    first_ok
        && name.len() <= MAX_NAME_LEN
        && bytes.all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-')
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Kubernetes,
    Docker,
    E2b,
    Opensandbox,
}

impl Backend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Backend::Kubernetes => "kubernetes",
            Backend::Docker => "docker",
            Backend::E2b => "e2b",
            Backend::Opensandbox => "opensandbox",
        }
    }

    fn runs_registered_image(&self) -> bool {
        matches!(self, Backend::Kubernetes | Backend::Docker)
    }
}

impl FromStr for Backend {
    type Err = ProfileInvalid;

    fn from_str(text: &str) -> Result<Backend, ProfileInvalid> {
        [
            Backend::Kubernetes,
            Backend::Docker,
            Backend::E2b,
            Backend::Opensandbox,
        ]
        .into_iter()
        .find(|backend| backend.as_str() == text)
        .ok_or(ProfileInvalid::BadBackend)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageDigest(String);

impl ImageDigest {
    pub fn parse(text: &str) -> Result<ImageDigest, ProfileInvalid> {
        let hex = text
            .strip_prefix("sha256:")
            .ok_or(ProfileInvalid::BadDigest)?;
        let valid = hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        if valid {
            Ok(ImageDigest(text.to_owned()))
        } else {
            Err(ProfileInvalid::BadDigest)
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What a session costs. Both prices are stated (ruling 94): an explicit 0 is a free profile, and
/// a missing price is refused where a profile is written, never read as 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxPrice {
    pub per_second: Decimal,
    pub per_session: Decimal,
}

impl SandboxPrice {
    fn validate(&self) -> Result<(), ProfileInvalid> {
        let negative = self.per_second.is_sign_negative() || self.per_session.is_sign_negative();
        if negative {
            Err(ProfileInvalid::NegativePrice)
        } else {
            Ok(())
        }
    }

    /// The override entry that prices the profile; it is the content of
    /// `model_price_overrides["sandbox_profile/<id>"]`.
    pub fn override_entry(&self) -> Result<Map<String, Value>, serde_json::Error> {
        let number = |value: Decimal| serde_json::from_str::<Value>(&value.normalize().to_string());
        let mut entry = Map::new();
        entry.insert(SANDBOX_SECOND_KEY.to_owned(), number(self.per_second)?);
        entry.insert(SANDBOX_SESSION_KEY.to_owned(), number(self.per_session)?);
        Ok(entry)
    }

    /// The price an override entry carries; `None` when either field is missing or is not a
    /// number, so an entry that does not state both prices prices nothing.
    pub fn from_override_entry(entry: &Map<String, Value>) -> Option<SandboxPrice> {
        let read = |key: &str| {
            entry
                .get(key)
                .and_then(Value::as_number)
                .and_then(|number| Decimal::from_str_exact(&number.to_string()).ok())
        };
        Some(SandboxPrice {
            per_second: read(SANDBOX_SECOND_KEY)?,
            per_session: read(SANDBOX_SESSION_KEY)?,
        })
    }
}

pub const SANDBOX_SECOND_KEY: &str = "sandbox_cost_per_second";
pub const SANDBOX_SESSION_KEY: &str = "sandbox_cost_per_session";

/// The name of the override entry that prices a profile.
pub fn price_entry_name(profile: crate::ids::SandboxProfileId) -> String {
    format!("sandbox_profile/{profile}")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EgressRule {
    Host(EgressTarget),
    Cidr(Ipv4Net),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EgressPolicy {
    DenyAllExceptGateway,
    Allowlist(Vec<EgressRule>),
}

fn normal_host(host: &str) -> String {
    host.trim_end_matches('.').to_ascii_lowercase()
}

impl EgressPolicy {
    pub fn from_json(value: &Value) -> Result<EgressPolicy, EgressInvalid> {
        let object = value.as_object().ok_or(EgressInvalid::Shape)?;
        let mode = object
            .get("mode")
            .and_then(Value::as_str)
            .ok_or(EgressInvalid::Shape)?;
        match mode {
            "deny_all_except_gateway" if object.len() == 1 => {
                Ok(EgressPolicy::DenyAllExceptGateway)
            }
            "allowlist" if object.len() == 2 => {
                let targets = object
                    .get("targets")
                    .and_then(Value::as_array)
                    .ok_or(EgressInvalid::Shape)?;
                let rules = targets
                    .iter()
                    .map(rule_from_json)
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(EgressPolicy::Allowlist(rules))
            }
            _ => Err(EgressInvalid::Shape),
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            EgressPolicy::DenyAllExceptGateway => json!({"mode": "deny_all_except_gateway"}),
            EgressPolicy::Allowlist(rules) => {
                let targets: Vec<Value> = rules
                    .iter()
                    .map(|rule| match rule {
                        EgressRule::Host(target) => {
                            json!({"host": target.host, "port": target.port})
                        }
                        EgressRule::Cidr(net) => json!({"cidr": net.to_string()}),
                    })
                    .collect();
                json!({"mode": "allowlist", "targets": targets})
            }
        }
    }

    pub fn validate(&self) -> Result<(), EgressInvalid> {
        let EgressPolicy::Allowlist(rules) = self else {
            return Ok(());
        };
        if rules.is_empty() || rules.len() > MAX_EGRESS_RULES {
            return Err(EgressInvalid::RuleCount);
        }
        rules.iter().try_for_each(|rule| match rule {
            EgressRule::Host(target) => egress_allowed(target)
                .then_some(())
                .ok_or(EgressInvalid::TargetNotAllowed),
            EgressRule::Cidr(net) => validate_cidr(net),
        })
    }

    /// Whether everything this policy lets a sandbox reach is also reachable under `parent`.
    pub fn within(&self, parent: &EgressPolicy) -> bool {
        match (parent, self) {
            (_, EgressPolicy::DenyAllExceptGateway) => true,
            (EgressPolicy::DenyAllExceptGateway, EgressPolicy::Allowlist(_)) => false,
            (EgressPolicy::Allowlist(allowed), EgressPolicy::Allowlist(wanted)) => wanted
                .iter()
                .all(|rule| allowed.iter().any(|parent| covers(parent, rule))),
        }
    }
}

fn rule_from_json(value: &Value) -> Result<EgressRule, EgressInvalid> {
    let object = value.as_object().ok_or(EgressInvalid::Shape)?;
    if let Some(cidr) = object.get("cidr") {
        let net = cidr
            .as_str()
            .filter(|_| object.len() == 1)
            .ok_or(EgressInvalid::Shape)?
            .parse::<Ipv4Net>()
            .map_err(|_| EgressInvalid::CidrShape)?;
        return Ok(EgressRule::Cidr(net.trunc()));
    }
    let host = object
        .get("host")
        .and_then(Value::as_str)
        .filter(|_| object.len() == 2)
        .ok_or(EgressInvalid::Shape)?;
    let port = object
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|port| u16::try_from(port).ok())
        .ok_or(EgressInvalid::Shape)?;
    Ok(EgressRule::Host(EgressTarget {
        host: normal_host(host),
        port,
    }))
}

fn validate_cidr(net: &Ipv4Net) -> Result<(), EgressInvalid> {
    if net.prefix_len() < MIN_CIDR_PREFIX {
        return Err(EgressInvalid::CidrShape);
    }
    let first = u32::from(net.network());
    let blocks: u32 = if net.prefix_len() >= 24 {
        1
    } else {
        1 << (24 - net.prefix_len())
    };
    let internal = (0..blocks).any(|block| {
        let base = first.wrapping_add(block << 8);
        is_internal_ip(IpAddr::V4(Ipv4Addr::from(base)))
    });
    if internal {
        Err(EgressInvalid::CidrInternal)
    } else {
        Ok(())
    }
}

fn covers(parent: &EgressRule, child: &EgressRule) -> bool {
    match (parent, child) {
        (EgressRule::Host(p), EgressRule::Host(c)) => {
            normal_host(&p.host) == normal_host(&c.host) && p.port == c.port
        }
        (EgressRule::Cidr(p), EgressRule::Host(c)) => normal_host(&c.host)
            .parse::<Ipv4Addr>()
            .is_ok_and(|ip| p.contains(&ip)),
        (EgressRule::Cidr(p), EgressRule::Cidr(c)) => p.contains(c),
        (EgressRule::Host(_), EgressRule::Cidr(_)) => false,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxProfile {
    pub backend: Backend,
    pub image: Option<ImageDigest>,
    pub cpu: Option<Decimal>,
    pub memory_mib: Option<u64>,
    pub disk_mib: Option<u64>,
    pub pids: Option<u32>,
    pub max_session_seconds: u32,
    pub max_turn_seconds: u32,
    pub egress: EgressPolicy,
    pub allowed_harnesses: BTreeSet<Harness>,
    pub price: SandboxPrice,
}

impl SandboxProfile {
    pub fn validate(&self) -> Result<(), ProfileInvalid> {
        if self.backend.runs_registered_image() && self.image.is_none() {
            return Err(ProfileInvalid::MissingImage);
        }
        let zero = [
            ("cpu", self.cpu.is_some_and(|cpu| cpu <= Decimal::ZERO)),
            ("memory_mib", self.memory_mib == Some(0)),
            ("disk_mib", self.disk_mib == Some(0)),
            ("pids", self.pids == Some(0)),
            ("max_session_seconds", self.max_session_seconds == 0),
            ("max_turn_seconds", self.max_turn_seconds == 0),
        ];
        if let Some((name, _)) = zero.into_iter().find(|(_, refused)| *refused) {
            return Err(ProfileInvalid::ZeroLimit(name));
        }
        if self.max_turn_seconds > self.max_session_seconds {
            return Err(ProfileInvalid::TurnLongerThanSession);
        }
        self.price.validate()?;
        self.egress.validate()?;
        Ok(())
    }

    /// A session lives no longer than the deployment's `harness.session_ttl`, so a profile that
    /// promises a longer one is refused rather than silently shortened (ruling 125).
    pub fn within_session_ttl(&self, session_ttl: Duration) -> Result<(), ProfileInvalid> {
        if u64::from(self.max_session_seconds) > session_ttl.as_secs() {
            return Err(ProfileInvalid::SessionLongerThanTtl {
                ttl_secs: session_ttl.as_secs(),
            });
        }
        Ok(())
    }

    /// Fail closed: a profile that lists no harness serves none.
    pub fn permits_harness(&self, harness: Harness) -> bool {
        self.allowed_harnesses.contains(&harness)
    }
}

fn within<T: PartialOrd>(parent: Option<T>, child: Option<T>) -> bool {
    match (parent, child) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(parent), Some(child)) => child <= parent,
    }
}

/// Whether `child` only tightens `parent`. Every derived profile satisfies it when it is written
/// and again whenever its parent changes.
pub fn check_derived(parent: &SandboxProfile, child: &SandboxProfile) -> Result<(), DeriveError> {
    child.validate()?;
    if child.backend != parent.backend {
        return Err(DeriveError::BackendChanged);
    }
    if child.image != parent.image {
        return Err(DeriveError::ImageChanged);
    }
    let limits = [
        ("cpu", within(parent.cpu, child.cpu)),
        ("memory_mib", within(parent.memory_mib, child.memory_mib)),
        ("disk_mib", within(parent.disk_mib, child.disk_mib)),
        ("pids", within(parent.pids, child.pids)),
        (
            "max_session_seconds",
            child.max_session_seconds <= parent.max_session_seconds,
        ),
        (
            "max_turn_seconds",
            child.max_turn_seconds <= parent.max_turn_seconds,
        ),
    ];
    if let Some((name, _)) = limits.into_iter().find(|(_, ok)| !ok) {
        return Err(DeriveError::Exceeds(name));
    }
    if !child.allowed_harnesses.is_subset(&parent.allowed_harnesses) {
        return Err(DeriveError::HarnessNotSubset);
    }
    if !child.egress.within(&parent.egress) {
        return Err(DeriveError::EgressNotSubset);
    }
    let cheaper = child.price.per_second < parent.price.per_second
        || child.price.per_session < parent.price.per_session;
    if cheaper {
        return Err(DeriveError::PriceLowered);
    }
    Ok(())
}

/// What an organization asks for when it derives a profile; `None` keeps the parent's value. The
/// price is always stated (ruling 94), and it cannot be below the parent's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeriveRequest {
    pub image: Option<ImageDigest>,
    pub cpu: Option<Decimal>,
    pub memory_mib: Option<u64>,
    pub disk_mib: Option<u64>,
    pub pids: Option<u32>,
    pub max_session_seconds: Option<u32>,
    pub max_turn_seconds: Option<u32>,
    pub egress: Option<EgressPolicy>,
    pub allowed_harnesses: Option<BTreeSet<Harness>>,
    pub price: SandboxPrice,
}

pub fn derive(
    parent: &SandboxProfile,
    request: &DeriveRequest,
) -> Result<SandboxProfile, DeriveError> {
    if request
        .image
        .as_ref()
        .is_some_and(|image| Some(image) != parent.image.as_ref())
    {
        return Err(DeriveError::ImageChanged);
    }
    let child = SandboxProfile {
        backend: parent.backend,
        image: parent.image.clone(),
        cpu: request.cpu.or(parent.cpu),
        memory_mib: request.memory_mib.or(parent.memory_mib),
        disk_mib: request.disk_mib.or(parent.disk_mib),
        pids: request.pids.or(parent.pids),
        max_session_seconds: request
            .max_session_seconds
            .unwrap_or(parent.max_session_seconds),
        max_turn_seconds: request.max_turn_seconds.unwrap_or(parent.max_turn_seconds),
        egress: request
            .egress
            .clone()
            .unwrap_or_else(|| parent.egress.clone()),
        allowed_harnesses: request
            .allowed_harnesses
            .clone()
            .unwrap_or_else(|| parent.allowed_harnesses.clone()),
        price: request.price,
    };
    check_derived(parent, &child)?;
    Ok(child)
}

const MAX_TOOL_TEXT_LEN: usize = 128;
const MAX_TOOL_TIMEOUT_SECONDS: u64 = 86_400;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolConfigInvalid {
    #[error("`{0}` is not a setting a tool takes; backend credentials live only in the runner")]
    UnknownKey(String),
    #[error("`{0}` is not valid")]
    BadValue(&'static str),
}

/// A tool's `config` is an allowlist of plain settings. The backend credentials of a tool live in
/// the runner only, so a key that could carry one is refused instead of stored.
pub fn validate_tool_config(config: &Map<String, Value>) -> Result<(), ToolConfigInvalid> {
    let plain_text = |value: &Value| {
        value.as_str().is_some_and(|text| {
            !text.is_empty()
                && text.len() <= MAX_TOOL_TEXT_LEN
                && text
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        })
    };
    config
        .iter()
        .try_for_each(|(key, value)| match key.as_str() {
            "template" if plain_text(value) => Ok(()),
            "region" if plain_text(value) => Ok(()),
            "timeout_seconds"
                if value
                    .as_u64()
                    .is_some_and(|seconds| (1..=MAX_TOOL_TIMEOUT_SECONDS).contains(&seconds)) =>
            {
                Ok(())
            }
            "template" => Err(ToolConfigInvalid::BadValue("template")),
            "region" => Err(ToolConfigInvalid::BadValue("region")),
            "timeout_seconds" => Err(ToolConfigInvalid::BadValue("timeout_seconds")),
            other => Err(ToolConfigInvalid::UnknownKey(other.to_owned())),
        })
}
