//! The built-in catalogs an administrator browses to add a server (design §8.10.14, §8.10.15):
//! well-known public MCP servers and OpenAPI descriptions. They are read-only data compiled into
//! the binary; an entry holds no credential, and adding one still goes through the server write
//! validation and the outbound URL policy like any other definition.

use std::sync::OnceLock;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::AdminResource;
use litellm_ports::tenancy::Actor;
use serde::{Deserialize, Serialize};

const MCP_SERVERS: &str = include_str!("embedded_catalog/mcp_servers.json");
const OPENAPI_SPECS: &str = include_str!("embedded_catalog/openapi_specs.json");

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpCatalogEntry {
    pub id: String,
    pub title: String,
    pub description: String,
    pub category: String,
    pub transport: String,
    pub url: String,
    pub auth: String,
    pub homepage: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenapiCatalogEntry {
    pub id: String,
    pub title: String,
    pub description: String,
    pub category: String,
    pub spec_url: String,
    pub homepage: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogReadError {
    #[error("not permitted")]
    Forbidden,
    #[error("the built-in catalog is unreadable")]
    Unreadable,
}

pub trait EmbeddedCatalogFlows: Send + Sync + 'static {
    /// The servers whose title, description or id contains `query` (case-insensitive) and whose
    /// category is `category`, when given.
    fn discover(
        &self,
        actor: &Actor,
        query: Option<&str>,
        category: Option<&str>,
    ) -> Result<Vec<McpCatalogEntry>, CatalogReadError>;

    fn openapi(&self, actor: &Actor) -> Result<Vec<OpenapiCatalogEntry>, CatalogReadError>;
}

fn servers() -> Result<&'static [McpCatalogEntry], CatalogReadError> {
    static PARSED: OnceLock<Result<Vec<McpCatalogEntry>, String>> = OnceLock::new();
    PARSED
        .get_or_init(|| serde_json::from_str(MCP_SERVERS).map_err(|error| error.to_string()))
        .as_deref()
        .map_err(|error| {
            tracing::error!(%error, "mcp_embedded_catalog_unreadable");
            CatalogReadError::Unreadable
        })
}

fn specs() -> Result<&'static [OpenapiCatalogEntry], CatalogReadError> {
    static PARSED: OnceLock<Result<Vec<OpenapiCatalogEntry>, String>> = OnceLock::new();
    PARSED
        .get_or_init(|| serde_json::from_str(OPENAPI_SPECS).map_err(|error| error.to_string()))
        .as_deref()
        .map_err(|error| {
            tracing::error!(%error, "mcp_embedded_catalog_unreadable");
            CatalogReadError::Unreadable
        })
}

/// The catalogs of the binary, read by administrators who may read `mcp-catalog`.
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddedCatalogs;

/// `platform_viewer`, `org_admin` and above (§8.10.23, ruling 137): the catalog is global data, so
/// a reader is whoever reads `mcp-catalog` across the platform or in some organization of its
/// visible scope (the SSOT); a team or project role, or reading only its own objects, is refused.
fn permit(actor: &Actor) -> Result<(), CatalogReadError> {
    match visible_scope(&actor.subject, AdminResource::McpCatalog) {
        VisibleScope::Platform | VisibleScope::Orgs(_) => Ok(()),
        VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => Ok(()),
        VisibleScope::Scoped { .. }
        | VisibleScope::Teams(_)
        | VisibleScope::Projects(_)
        | VisibleScope::Own { .. }
        | VisibleScope::Nothing => Err(CatalogReadError::Forbidden),
    }
}

impl EmbeddedCatalogFlows for EmbeddedCatalogs {
    fn discover(
        &self,
        actor: &Actor,
        query: Option<&str>,
        category: Option<&str>,
    ) -> Result<Vec<McpCatalogEntry>, CatalogReadError> {
        permit(actor)?;
        let needle = query.map(str::to_lowercase);
        Ok(servers()?
            .iter()
            .filter(|entry| {
                needle.as_deref().is_none_or(|needle| {
                    [&entry.id, &entry.title, &entry.description]
                        .iter()
                        .any(|text| text.to_lowercase().contains(needle))
                }) && category.is_none_or(|wanted| entry.category == wanted)
            })
            .cloned()
            .collect())
    }

    fn openapi(&self, actor: &Actor) -> Result<Vec<OpenapiCatalogEntry>, CatalogReadError> {
        permit(actor)?;
        Ok(specs()?.to_vec())
    }
}
