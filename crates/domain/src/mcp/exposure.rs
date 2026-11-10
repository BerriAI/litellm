//! Network exposure and client allowlist (design §8.10.7).

use std::net::IpAddr;

use ipnet::IpNet;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllowedClient {
    pub alias: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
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
