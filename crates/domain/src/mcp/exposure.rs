//! Network exposure and client allowlist (design §8.10.7).

use std::collections::BTreeSet;
use std::net::IpAddr;

use ipnet::IpNet;
use serde::{Deserialize, Serialize};

use super::semantic::SettingsInvalid;
use super::server::NetworkExposure;

/// `internal_only` servers are visible only to clients inside the configured internal CIDRs.
pub fn visible_by_network(
    exposure: NetworkExposure,
    client_ip: IpAddr,
    internal_cidrs: &[IpNet],
) -> bool {
    match exposure {
        NetworkExposure::Public => true,
        NetworkExposure::InternalOnly => internal_cidrs.iter().any(|net| net.contains(&client_ip)),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllowedClient {
    pub alias: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientAllowlist {
    pub enabled: bool,
    pub allowed: Vec<AllowedClient>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ClientDenied {
    #[error("the client application could not be identified")]
    Unidentified,
    #[error("the client application is not allowed")]
    NotAllowed,
}

pub fn client_allowed(cfg: &ClientAllowlist, identified: Option<&str>) -> Result<(), ClientDenied> {
    if !cfg.enabled {
        return Ok(());
    }
    let client = identified.ok_or(ClientDenied::Unidentified)?;
    if cfg.allowed.iter().any(|a| a.value == client) {
        Ok(())
    } else {
        Err(ClientDenied::NotAllowed)
    }
}

/// What an organization overrides of the client allowlist.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientAllowlistOverride {
    pub enabled: Option<bool>,
    pub allowed: Option<Vec<AllowedClient>>,
}

impl ClientAllowlist {
    pub fn validate(&self) -> Result<(), SettingsInvalid> {
        let mut values = BTreeSet::new();
        for client in &self.allowed {
            if client.alias.trim().is_empty()
                || client.value.trim().is_empty()
                || !values.insert(client.value.as_str())
            {
                return Err(SettingsInvalid::AllowedClient);
            }
        }
        if self.enabled && self.allowed.is_empty() {
            return Err(SettingsInvalid::EmptyAllowlist);
        }
        Ok(())
    }

    /// The allowlist an organization runs under, for a write: an override may switch the list on
    /// and shorten it, never switch an enabled platform list off or add a client to it.
    pub fn narrowed_by(
        &self,
        over: &ClientAllowlistOverride,
    ) -> Result<ClientAllowlist, SettingsInvalid> {
        let enabled = over.enabled.unwrap_or(self.enabled);
        if self.enabled && !enabled {
            return Err(SettingsInvalid::WidensGlobal("enabled"));
        }
        let allowed = over.allowed.clone().unwrap_or_else(|| self.allowed.clone());
        if self.enabled
            && allowed
                .iter()
                .any(|client| self.allowed.iter().all(|base| base.value != client.value))
        {
            return Err(SettingsInvalid::WidensGlobal("allowed"));
        }
        let narrowed = ClientAllowlist { enabled, allowed };
        narrowed.validate()?;
        Ok(narrowed)
    }

    /// What an organization runs under when its stored override is read against the platform
    /// list as it stands now: a platform change that narrows after the override was written
    /// wins, so an old override never admits a client the platform list no longer does.
    pub fn clamped_by(&self, over: &ClientAllowlistOverride) -> ClientAllowlist {
        let wanted = over.allowed.as_ref();
        if self.enabled {
            ClientAllowlist {
                enabled: true,
                allowed: self
                    .allowed
                    .iter()
                    .filter(|base| {
                        wanted.is_none_or(|list| list.iter().any(|c| c.value == base.value))
                    })
                    .cloned()
                    .collect(),
            }
        } else {
            ClientAllowlist {
                enabled: over.enabled.unwrap_or(false),
                allowed: wanted.cloned().unwrap_or_default(),
            }
        }
    }
}

/// Whether `tools/list` shows the two tool search virtual tools by default (design §8.10.11).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSearchSettings {
    pub default_on: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSearchOverride {
    pub default_on: Option<bool>,
}

impl ToolSearchSettings {
    pub fn narrowed_by(
        &self,
        over: &ToolSearchOverride,
    ) -> Result<ToolSearchSettings, SettingsInvalid> {
        let default_on = over.default_on.unwrap_or(self.default_on);
        if default_on && !self.default_on {
            return Err(SettingsInvalid::WidensGlobal("default_on"));
        }
        Ok(ToolSearchSettings { default_on })
    }

    pub fn clamped_by(&self, over: &ToolSearchOverride) -> ToolSearchSettings {
        ToolSearchSettings {
            default_on: self.default_on && over.default_on.unwrap_or(true),
        }
    }
}

/// Whether the public catalog may be served at all. The bootstrap switch
/// `mcp.public_registry.enabled` must also be on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicCatalogSettings {
    pub enabled: bool,
}

impl Default for PublicCatalogSettings {
    fn default() -> PublicCatalogSettings {
        PublicCatalogSettings { enabled: true }
    }
}

