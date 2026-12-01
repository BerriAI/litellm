//! The public MCP registry (design §8.10.15, OD-12): the global servers an administrator marked
//! `public_listing` whose network exposure is `public`, in the MCP registry `server.json` shape
//! with a remote at `{public_base_url}/{name}/mcp`, plus the aggregate entry at `/mcp`. It lists
//! names and descriptions of the gateway's own endpoints; no upstream URL, header or credential
//! of any server ever appears in it.

use std::future::Future;

use litellm_ports::mcp::{PublicServer, PublicServers};
use serde_json::{Value, json};
use url::Url;

/// The schema of the registry entries the gateway writes.
pub const REGISTRY_SCHEMA: &str =
    "https://static.modelcontextprotocol.io/schemas/2025-07-09/server.schema.json";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    /// The registry is not served: switched off in the bootstrap configuration or in the
    /// platform settings.
    #[error("the public registry is not enabled")]
    Disabled,
    #[error("the registry source is unavailable")]
    Unavailable,
}

pub trait PublicRegistryFlows: Send + Sync + 'static {
    /// The registry document, `{"servers": [...]}`.
    fn registry(&self) -> impl Future<Output = Result<Value, RegistryError>> + Send;
}

/// Whether the platform settings allow the public catalog (the bootstrap switch is checked by
/// the service itself).
pub trait PublicCatalogSwitch: Send + Sync {
    fn enabled(&self) -> impl Future<Output = bool> + Send;
}

pub struct PublicRegistryService<P, W> {
    servers: P,
    switch: W,
    bootstrap_enabled: bool,
    base: Url,
}

impl<P: PublicServers, W: PublicCatalogSwitch> PublicRegistryService<P, W> {
    /// `base` is the externally reachable origin of the gateway (`public_base_url`).
    pub fn new(
        servers: P,
        switch: W,
        bootstrap_enabled: bool,
        base: Url,
    ) -> PublicRegistryService<P, W> {
        PublicRegistryService {
            servers,
            switch,
            bootstrap_enabled,
            base,
        }
    }

    fn remote(&self, path: &str) -> Option<String> {
        self.base.join(path).ok().map(String::from)
    }

    fn entry(&self, name: &str, description: &str, path: &str) -> Option<Value> {
        let url = self.remote(path)?;
        Some(json!({
            "$schema": REGISTRY_SCHEMA,
            "name": name,
            "description": description,
            "version": "1.0.0",
            "remotes": [{"type": "streamable-http", "url": url}],
        }))
    }

    fn server_entry(&self, server: &PublicServer) -> Option<Value> {
        self.entry(
            &format!("gateway/{}", server.name),
            server.description.as_deref().unwrap_or(&server.name),
            &format!("{}/mcp", server.name),
        )
    }
}

impl<P: PublicServers + 'static, W: PublicCatalogSwitch + 'static> PublicRegistryFlows
    for PublicRegistryService<P, W>
{
    async fn registry(&self) -> Result<Value, RegistryError> {
        if !self.bootstrap_enabled || !self.switch.enabled().await {
            return Err(RegistryError::Disabled);
        }
        let listed = self.servers.list().await.map_err(|error| {
            tracing::error!(%error, "mcp_public_registry_source_failed");
            RegistryError::Unavailable
        })?;
        let mut servers: Vec<Value> = self
            .entry(
                "gateway/aggregate",
                "Every public server of this gateway behind one endpoint.",
                "mcp",
            )
            .into_iter()
            .collect();
        servers.extend(listed.iter().filter_map(|server| self.server_entry(server)));
        Ok(json!({ "servers": servers }))
    }
}
