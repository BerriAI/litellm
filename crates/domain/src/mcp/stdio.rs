//! stdio MCP server specifications executed by sandbox-runner (design §8.10.13).

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::time::Duration;

use super::name::Prefix;
use super::server::forbidden_header;
use super::variable::VarScope;
use crate::ids::CredentialId;
use crate::net::is_internal_ip;

pub const MAX_HEADER_VALUE_LEN: usize = 4 * 1024;
const MAX_ENV_NAME_LEN: usize = 128;
const MAX_ENV_LITERAL_LEN: usize = 4 * 1024;
const MAX_PACKAGE_LEN: usize = 214;
const MAX_INTEGRITY_LEN: usize = 1024;
const METADATA_HOSTS: [&str; 3] = ["metadata.google.internal", "metadata", "instance-data"];
const DENIED_ENV: [&str; 7] = [
    "PATH",
    "NODE_OPTIONS",
    "NODE_PATH",
    "PYTHONSTARTUP",
    "PYTHONPATH",
    "PYTHONHOME",
    "BASH_ENV",
];
const DENIED_ENV_PREFIXES: [&str; 2] = ["LD_", "DYLD_"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRef(String);

impl ImageRef {
    /// `registry/name@sha256:<64 lowercase hex>`; a tag alone is not an identity.
    pub fn parse(raw: &str) -> Option<ImageRef> {
        let (name, digest) = raw.split_once("@sha256:")?;
        let name_ok = !name.is_empty()
            && name.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'/' | b':')
            });
        let digest_ok = digest.len() == 64
            && digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        (name_ok && digest_ok && !name.starts_with(['-', '/'])).then(|| ImageRef(raw.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ecosystem {
    Npm,
    Pypi,
    Deno,
}

persisted_names!(Ecosystem, name, { Npm => "npm", Pypi => "pypi", Deno => "deno" });

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Runtime {
    Image {
        reference: ImageRef,
    },
    Package {
        ecosystem: Ecosystem,
        package: String,
        exact_version: String,
        integrity: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvItem {
    Literal {
        name: String,
        value: String,
    },
    CredentialRef {
        name: String,
        credential: CredentialId,
    },
    Variable {
        name: String,
        variable: String,
    },
    RequestHeader {
        name: String,
        header: String,
    },
}

impl EnvItem {
    fn name(&self) -> &str {
        match self {
            EnvItem::Literal { name, .. }
            | EnvItem::CredentialRef { name, .. }
            | EnvItem::Variable { name, .. }
            | EnvItem::RequestHeader { name, .. } => name,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isolation {
    PerUser,
    PerSession,
    Shared,
}

persisted_names!(Isolation, name, {
    PerUser => "per_user",
    PerSession => "per_session",
    Shared => "shared",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resources {
    pub cpu_millis: u32,
    pub memory_mib: u32,
    pub pids: u32,
    pub tmp_disk_mib: u32,
    pub max_lifetime: Duration,
    pub idle_ttl: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EgressTarget {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StdioSpec {
    pub name: String,
    pub version: u32,
    pub runtime: Runtime,
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<EnvItem>,
    pub isolation: Isolation,
    pub resources: Resources,
    pub egress: Vec<EgressTarget>,
}

/// What the runner and the server declare, supplied by the caller so the domain stays pure.
#[derive(Debug, Clone)]
pub struct SpecContext {
    pub allowed_commands: Vec<String>,
    pub declared_variables: BTreeMap<String, VarScope>,
    pub max_resources: Resources,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SpecInvalid {
    #[error("the spec name must match [a-z0-9_]{{1,64}}")]
    BadName,
    #[error("the spec version must be at least 1")]
    BadVersion,
    #[error("the command must be a plain executable name")]
    BadCommandShape,
    #[error("the command `{0}` is not on the allowlist")]
    CommandNotAllowed(String),
    #[error("an argument contains NUL")]
    ArgContainsNul,
    #[error("environment variable `{0}` has an invalid name")]
    BadEnvName(String),
    #[error("environment variable `{0}` is not allowed")]
    DeniedEnvName(String),
    #[error("environment variable `{0}` is listed twice")]
    DuplicateEnvName(String),
    #[error("environment variable `{0}` has an invalid value")]
    BadEnvValue(String),
    #[error("environment variable `{0}` reads the header `{1}`, which is not allowed")]
    BadRequestHeader(String, String),
    #[error("environment variable `{0}` references the undeclared variable `{1}`")]
    UndeclaredVariable(String, String),
    #[error("a spec that reads user variables or request headers cannot be shared")]
    SharedWithPerCallerInput,
    #[error("the package name is invalid")]
    BadPackageName,
    #[error("the package version must be exact")]
    InexactVersion,
    #[error("the package needs an integrity value")]
    MissingIntegrity,
    #[error("the egress target `{0}` is not allowed")]
    BadEgress(String),
    #[error("resource `{0}` must be between 1 and the platform limit")]
    ResourceOutOfRange(&'static str),
}

pub fn validate_header_value(value: &str) -> bool {
    value.len() <= MAX_HEADER_VALUE_LEN && !value.contains(['\0', '\r', '\n'])
}

fn valid_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_uppercase() || b == b'_')
        && name.len() <= MAX_ENV_NAME_LEN
        && bytes.all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn denied_env_name(name: &str) -> bool {
    DENIED_ENV.contains(&name) || DENIED_ENV_PREFIXES.iter().any(|p| name.starts_with(p))
}

fn check_command(spec: &StdioSpec, ctx: &SpecContext) -> Result<(), SpecInvalid> {
    let plain = !spec.command.starts_with('-')
        && !spec.command.is_empty()
        && spec
            .command
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'));
    if !plain {
        return Err(SpecInvalid::BadCommandShape);
    }
    if !ctx.allowed_commands.contains(&spec.command) {
        return Err(SpecInvalid::CommandNotAllowed(spec.command.clone()));
    }
    if spec.args.iter().any(|a| a.contains('\0')) {
        return Err(SpecInvalid::ArgContainsNul);
    }
    Ok(())
}

fn check_env_item(item: &EnvItem, ctx: &SpecContext) -> Result<bool, SpecInvalid> {
    let name = item.name();
    if !valid_env_name(name) {
        return Err(SpecInvalid::BadEnvName(name.to_owned()));
    }
    if denied_env_name(name) {
        return Err(SpecInvalid::DeniedEnvName(name.to_owned()));
    }
    match item {
        EnvItem::Literal { value, .. } => {
            if value.len() > MAX_ENV_LITERAL_LEN || value.contains('\0') {
                return Err(SpecInvalid::BadEnvValue(name.to_owned()));
            }
            Ok(false)
        }
        EnvItem::CredentialRef { .. } => Ok(false),
        EnvItem::Variable { variable, .. } => match ctx.declared_variables.get(variable) {
            Some(scope) => Ok(*scope == VarScope::User),
            None => Err(SpecInvalid::UndeclaredVariable(
                name.to_owned(),
                variable.clone(),
            )),
        },
        EnvItem::RequestHeader { header, .. } => {
            let lower = header.to_ascii_lowercase();
            let token = !lower.is_empty()
                && lower
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
            if !token || lower.len() <= 2 || !lower.starts_with("x-") || forbidden_header(&lower) {
                return Err(SpecInvalid::BadRequestHeader(
                    name.to_owned(),
                    header.clone(),
                ));
            }
            Ok(true)
        }
    }
}

fn check_env(spec: &StdioSpec, ctx: &SpecContext) -> Result<(), SpecInvalid> {
    let mut seen = BTreeSet::new();
    let mut per_caller = false;
    for item in &spec.env {
        per_caller |= check_env_item(item, ctx)?;
        if !seen.insert(item.name()) {
            return Err(SpecInvalid::DuplicateEnvName(item.name().to_owned()));
        }
    }
    if per_caller && spec.isolation == Isolation::Shared {
        return Err(SpecInvalid::SharedWithPerCallerInput);
    }
    Ok(())
}

fn exact_version(version: &str) -> bool {
    version.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-'))
        && !version
            .split('.')
            .any(|part| part.eq_ignore_ascii_case("x") || part.is_empty())
}

fn check_runtime(runtime: &Runtime) -> Result<(), SpecInvalid> {
    let Runtime::Package {
        package,
        exact_version: version,
        integrity,
        ..
    } = runtime
    else {
        return Ok(());
    };
    let name_ok = !package.is_empty()
        && package.len() <= MAX_PACKAGE_LEN
        && !package.starts_with(['-', '.'])
        && !package.contains("..")
        && package
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'@' | b'/' | b'.' | b'_' | b'-'));
    if !name_ok {
        return Err(SpecInvalid::BadPackageName);
    }
    if !exact_version(version) {
        return Err(SpecInvalid::InexactVersion);
    }
    let integrity_ok = !integrity.is_empty()
        && integrity.len() <= MAX_INTEGRITY_LEN
        && !integrity
            .chars()
            .any(|c| c.is_control() || c.is_whitespace());
    if !integrity_ok {
        return Err(SpecInvalid::MissingIntegrity);
    }
    Ok(())
}

pub(crate) fn egress_allowed(target: &EgressTarget) -> bool {
    if target.port == 0 {
        return false;
    }
    let host = target.host.trim_end_matches('.').to_ascii_lowercase();
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return !is_internal_ip(ip);
    }
    let name_ok = !host.is_empty()
        && host.len() <= 253
        && host
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'.'))
        && !host.starts_with(['-', '.'])
        && !host.contains("..");
    let last_label = host.rsplit('.').next().unwrap_or_default();
    let numeric_label =
        last_label.bytes().all(|b| b.is_ascii_digit()) || last_label.starts_with("0x");
    name_ok
        && !numeric_label
        && host != "localhost"
        && !host.ends_with(".localhost")
        && !METADATA_HOSTS.contains(&host.as_str())
}

fn check_resources(spec: &Resources, max: &Resources) -> Result<(), SpecInvalid> {
    let ranges: [(&'static str, u64, u64); 6] = [
        ("cpu_millis", spec.cpu_millis.into(), max.cpu_millis.into()),
        ("memory_mib", spec.memory_mib.into(), max.memory_mib.into()),
        ("pids", spec.pids.into(), max.pids.into()),
        (
            "tmp_disk_mib",
            spec.tmp_disk_mib.into(),
            max.tmp_disk_mib.into(),
        ),
        (
            "max_lifetime",
            spec.max_lifetime.as_secs(),
            max.max_lifetime.as_secs(),
        ),
        ("idle_ttl", spec.idle_ttl.as_secs(), max.idle_ttl.as_secs()),
    ];
    for (field, value, limit) in ranges {
        if value == 0 || value > limit {
            return Err(SpecInvalid::ResourceOutOfRange(field));
        }
    }
    Ok(())
}

pub fn validate_spec(spec: &StdioSpec, ctx: &SpecContext) -> Result<(), SpecInvalid> {
    if !Prefix::valid(&spec.name) {
        return Err(SpecInvalid::BadName);
    }
    if spec.version == 0 {
        return Err(SpecInvalid::BadVersion);
    }
    check_command(spec, ctx)?;
    check_runtime(&spec.runtime)?;
    check_env(spec, ctx)?;
    if let Some(bad) = spec.egress.iter().find(|t| !egress_allowed(t)) {
        return Err(SpecInvalid::BadEgress(format!("{}:{}", bad.host, bad.port)));
    }
    check_resources(&spec.resources, &ctx.max_resources)
}
