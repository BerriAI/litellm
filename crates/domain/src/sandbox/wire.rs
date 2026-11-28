//! The JSON bodies the gateway sends the runner and the runner answers (design §8.10.13). The
//! runner holds no spec table, so the resolved spec travels with the request and is validated
//! again on the runner side.

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::spec::InstanceKey;
use crate::ids::{CredentialId, InstanceId, McpServerId, McpStdioSpecId, OrgId};
use crate::mcp::stdio::{
    Ecosystem, EgressTarget, EnvItem, ImageRef, Isolation, Resources, Runtime, StdioSpec,
};
use crate::mcp::variable::VarScope;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("wire value `{0}` is invalid")]
pub struct WireInvalid(pub &'static str);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireRuntime {
    Image {
        reference: String,
    },
    Package {
        ecosystem: String,
        package: String,
        exact_version: String,
        integrity: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireEnv {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireResources {
    pub cpu_millis: u32,
    pub memory_mib: u32,
    pub pids: u32,
    pub tmp_disk_mib: u32,
    pub max_lifetime_secs: u64,
    pub idle_ttl_secs: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireEgress {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireSpec {
    pub name: String,
    pub version: u32,
    pub runtime: WireRuntime,
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<WireEnv>,
    pub variables: BTreeMap<String, String>,
    pub isolation: String,
    pub resources: WireResources,
    pub egress: Vec<WireEgress>,
}

impl WireSpec {
    pub fn from_spec(spec: &StdioSpec, variables: &BTreeMap<String, VarScope>) -> WireSpec {
        WireSpec {
            name: spec.name.clone(),
            version: spec.version,
            runtime: match &spec.runtime {
                Runtime::Image { reference } => WireRuntime::Image {
                    reference: reference.as_str().to_owned(),
                },
                Runtime::Package {
                    ecosystem,
                    package,
                    exact_version,
                    integrity,
                } => WireRuntime::Package {
                    ecosystem: ecosystem.name().to_owned(),
                    package: package.clone(),
                    exact_version: exact_version.clone(),
                    integrity: integrity.clone(),
                },
            },
            command: spec.command.clone(),
            args: spec.args.clone(),
            env: spec
                .env
                .iter()
                .map(|item| match item {
                    EnvItem::Literal { name, value } => WireEnv::Literal {
                        name: name.clone(),
                        value: value.clone(),
                    },
                    EnvItem::CredentialRef { name, credential } => WireEnv::CredentialRef {
                        name: name.clone(),
                        credential: *credential,
                    },
                    EnvItem::Variable { name, variable } => WireEnv::Variable {
                        name: name.clone(),
                        variable: variable.clone(),
                    },
                    EnvItem::RequestHeader { name, header } => WireEnv::RequestHeader {
                        name: name.clone(),
                        header: header.clone(),
                    },
                })
                .collect(),
            variables: variables
                .iter()
                .map(|(name, scope)| (name.clone(), scope.name().to_owned()))
                .collect(),
            isolation: spec.isolation.name().to_owned(),
            resources: WireResources {
                cpu_millis: spec.resources.cpu_millis,
                memory_mib: spec.resources.memory_mib,
                pids: spec.resources.pids,
                tmp_disk_mib: spec.resources.tmp_disk_mib,
                max_lifetime_secs: spec.resources.max_lifetime.as_secs(),
                idle_ttl_secs: spec.resources.idle_ttl.as_secs(),
            },
            egress: spec
                .egress
                .iter()
                .map(|t| WireEgress {
                    host: t.host.clone(),
                    port: t.port,
                })
                .collect(),
        }
    }

    pub fn into_spec(&self) -> Result<(StdioSpec, BTreeMap<String, VarScope>), WireInvalid> {
        let runtime = match &self.runtime {
            WireRuntime::Image { reference } => Runtime::Image {
                reference: ImageRef::parse(reference).ok_or(WireInvalid("runtime.reference"))?,
            },
            WireRuntime::Package {
                ecosystem,
                package,
                exact_version,
                integrity,
            } => Runtime::Package {
                ecosystem: ecosystem
                    .parse::<Ecosystem>()
                    .map_err(|_| WireInvalid("runtime.ecosystem"))?,
                package: package.clone(),
                exact_version: exact_version.clone(),
                integrity: integrity.clone(),
            },
        };
        let variables = self
            .variables
            .iter()
            .map(|(name, scope)| {
                scope
                    .parse::<VarScope>()
                    .map(|scope| (name.clone(), scope))
                    .map_err(|_| WireInvalid("variables"))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let spec = StdioSpec {
            name: self.name.clone(),
            version: self.version,
            runtime,
            command: self.command.clone(),
            args: self.args.clone(),
            env: self
                .env
                .iter()
                .map(|item| match item {
                    WireEnv::Literal { name, value } => EnvItem::Literal {
                        name: name.clone(),
                        value: value.clone(),
                    },
                    WireEnv::CredentialRef { name, credential } => EnvItem::CredentialRef {
                        name: name.clone(),
                        credential: *credential,
                    },
                    WireEnv::Variable { name, variable } => EnvItem::Variable {
                        name: name.clone(),
                        variable: variable.clone(),
                    },
                    WireEnv::RequestHeader { name, header } => EnvItem::RequestHeader {
                        name: name.clone(),
                        header: header.clone(),
                    },
                })
                .collect(),
            isolation: self
                .isolation
                .parse::<Isolation>()
                .map_err(|_| WireInvalid("isolation"))?,
            resources: Resources {
                cpu_millis: self.resources.cpu_millis,
                memory_mib: self.resources.memory_mib,
                pids: self.resources.pids,
                tmp_disk_mib: self.resources.tmp_disk_mib,
                max_lifetime: Duration::from_secs(self.resources.max_lifetime_secs),
                idle_ttl: Duration::from_secs(self.resources.idle_ttl_secs),
            },
            egress: self
                .egress
                .iter()
                .map(|t| EgressTarget {
                    host: t.host.clone(),
                    port: t.port,
                })
                .collect(),
        };
        Ok((spec, variables))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireKey {
    pub server: McpServerId,
    pub spec_version: u32,
    pub isolation_key: String,
    pub env_fingerprint: String,
}

impl WireKey {
    pub fn from_key(key: &InstanceKey) -> WireKey {
        WireKey {
            server: key.server,
            spec_version: key.spec_version,
            isolation_key: key.isolation_key.clone(),
            env_fingerprint: hex::encode(key.env_fingerprint),
        }
    }

    pub fn into_key(&self) -> Result<InstanceKey, WireInvalid> {
        let fingerprint = hex::decode(&self.env_fingerprint)
            .ok()
            .and_then(|bytes| <[u8; 32]>::try_from(bytes).ok())
            .ok_or(WireInvalid("key.env_fingerprint"))?;
        Ok(InstanceKey {
            server: self.server,
            spec_version: self.spec_version,
            isolation_key: self.isolation_key.clone(),
            env_fingerprint: fingerprint,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnsureBody {
    pub key: WireKey,
    pub spec_id: McpStdioSpecId,
    pub org: OrgId,
    pub purpose: String,
    pub secrets: String,
    pub spec: WireSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnsureReply {
    pub instance_id: InstanceId,
    pub bridge_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstanceReply {
    pub instance_id: InstanceId,
    pub key: WireKey,
    pub org: OrgId,
    pub state: String,
}
