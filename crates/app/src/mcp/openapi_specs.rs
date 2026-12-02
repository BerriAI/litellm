//! OpenAPI specs behind spec-backed MCP servers (design §8.10.14, §8.10.15): the stored document,
//! its refresh from the address it came from, and the preview of the tools it generates.
//!
//! A document is fetched through the outbound fetcher, which applies the destination policy of the
//! owner's scope (an organization's spec never reaches an internal address) and carries no gateway
//! credential. The stored text is judged before it is stored: it must parse and generate tools.

use std::collections::BTreeSet;
use std::future::Future;

use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, McpOpenapiSpecId, OrgId};
use litellm_domain::mcp::pin::ToolDef;
use litellm_ports::clock::IdGen;
pub use litellm_ports::mcp_server_ops::StoredOpenApiSpec;
use litellm_ports::mcp_server_ops::{OpenApiSpecRepo, OpenApiSpecRepoError};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope};
use litellm_ports::tenancy::Actor;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use crate::admin::tenancy::audit_entry;
use crate::platform::allowed;

const METHODS: [&str; 5] = ["get", "post", "put", "patch", "delete"];
const MAX_REF_DEPTH: usize = 16;
const MAX_NAME_LEN: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OpenApiSpecError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the document is not a usable OpenAPI 3 spec: {0}")]
    Invalid(&'static str),
    #[error("a spec with this name already exists")]
    NameTaken,
    #[error("the spec changed since it was read")]
    VersionConflict,
    #[error("the address may not be fetched")]
    FetchRefused,
    #[error("the document is larger than allowed")]
    TooLarge,
    #[error("the document could not be fetched")]
    FetchFailed,
    #[error("the spec has no address to refresh from")]
    NoSource,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<OpenApiSpecRepoError> for OpenApiSpecError {
    fn from(error: OpenApiSpecRepoError) -> OpenApiSpecError {
        match error {
            OpenApiSpecRepoError::NotFound => OpenApiSpecError::NotFound,
            OpenApiSpecRepoError::NameTaken => OpenApiSpecError::NameTaken,
            OpenApiSpecRepoError::VersionConflict => OpenApiSpecError::VersionConflict,
            OpenApiSpecRepoError::Db(detail) => {
                tracing::error!(event = "mcp_openapi_spec_store_failed", %detail);
                OpenApiSpecError::Unavailable
            }
        }
    }
}

impl From<FetchError> for OpenApiSpecError {
    fn from(error: FetchError) -> OpenApiSpecError {
        match error {
            FetchError::Refused => OpenApiSpecError::FetchRefused,
            FetchError::TooLarge => OpenApiSpecError::TooLarge,
            FetchError::Failed => OpenApiSpecError::FetchFailed,
        }
    }
}

/// Where the document of a new spec comes from.
#[derive(Debug, Clone)]
pub enum SpecSource {
    Url(Url),
    Inline(String),
}

pub trait OpenApiSpecFlows: Send + Sync + 'static {
    fn create(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        name: String,
        source: SpecSource,
    ) -> impl Future<Output = Result<StoredOpenApiSpec, OpenApiSpecError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: McpOpenapiSpecId,
    ) -> impl Future<Output = Result<StoredOpenApiSpec, OpenApiSpecError>> + Send;

    fn list(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Vec<StoredOpenApiSpec>, OpenApiSpecError>> + Send;

    /// Fetches the document again from its address.
    fn refresh(
        &self,
        actor: &Actor,
        id: McpOpenapiSpecId,
        expected_version: u64,
    ) -> impl Future<Output = Result<StoredOpenApiSpec, OpenApiSpecError>> + Send;

    /// The tools the stored document generates.
    fn preview(
        &self,
        actor: &Actor,
        id: McpOpenapiSpecId,
    ) -> impl Future<Output = Result<Vec<ToolDef>, OpenApiSpecError>> + Send;
}

pub struct OpenApiSpecService<R, F, G> {
    repo: R,
    fetcher: F,
    ids: G,
    max_bytes: u64,
}

impl<R: OpenApiSpecRepo, F: DocumentFetcher, G: IdGen> OpenApiSpecService<R, F, G> {
    pub fn new(repo: R, fetcher: F, ids: G, max_bytes: u64) -> OpenApiSpecService<R, F, G> {
        OpenApiSpecService {
            repo,
            fetcher,
            ids,
            max_bytes,
        }
    }

    fn permit(actor: &Actor, action: Action, owner: Option<OrgId>) -> Result<(), OpenApiSpecError> {
        allowed(actor, action, owner)
            .then_some(())
            .ok_or(OpenApiSpecError::Forbidden)
    }

    /// A spec the actor may not read is as absent as one that does not exist.
    async fn visible(
        &self,
        actor: &Actor,
        id: McpOpenapiSpecId,
    ) -> Result<StoredOpenApiSpec, OpenApiSpecError> {
        let spec = self.repo.get(id).await?.ok_or(OpenApiSpecError::NotFound)?;
        allowed(
            actor,
            Action::Read(AdminResource::McpOpenapiSpecs),
            spec.owner_org,
        )
        .then_some(spec)
        .ok_or(OpenApiSpecError::NotFound)
    }

    async fn download(&self, owner: Option<OrgId>, url: &Url) -> Result<String, OpenApiSpecError> {
        let scope = owner.map_or(FetchScope::Platform, FetchScope::Org);
        let document = self.fetcher.fetch(scope, url, self.max_bytes).await?;
        String::from_utf8(document.data.to_vec()).map_err(|_| OpenApiSpecError::Invalid("encoding"))
    }

    fn judged(&self, content: &str) -> Result<[u8; 32], OpenApiSpecError> {
        if u64::try_from(content.len()).unwrap_or(u64::MAX) > self.max_bytes {
            return Err(OpenApiSpecError::TooLarge);
        }
        tools_from_document(content)?;
        Ok(Sha256::digest(content.as_bytes()).into())
    }
}

impl<R, F, G> OpenApiSpecFlows for OpenApiSpecService<R, F, G>
where
    R: OpenApiSpecRepo + 'static,
    F: DocumentFetcher + 'static,
    G: IdGen + 'static,
{
    async fn create(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
        name: String,
        source: SpecSource,
    ) -> Result<StoredOpenApiSpec, OpenApiSpecError> {
        Self::permit(actor, Action::Write(AdminResource::McpOpenapiSpecs), owner)?;
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(OpenApiSpecError::Invalid("name"));
        }
        let (content, source_url, fetched_at) = match source {
            SpecSource::Url(url) => (
                self.download(owner, &url).await?,
                Some(url.to_string()),
                Some(Timestamp::now()),
            ),
            SpecSource::Inline(text) => (text, None, None),
        };
        let content_sha256 = self.judged(&content)?;
        let spec = StoredOpenApiSpec {
            id: McpOpenapiSpecId::new(self.ids.ulid()),
            owner_org: owner,
            name,
            source_url,
            content,
            content_sha256,
            fetched_at,
            version: 1,
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.create(&audit, &spec).await?)
    }

    async fn get(
        &self,
        actor: &Actor,
        id: McpOpenapiSpecId,
    ) -> Result<StoredOpenApiSpec, OpenApiSpecError> {
        self.visible(actor, id).await
    }

    async fn list(
        &self,
        actor: &Actor,
        owner: Option<OrgId>,
    ) -> Result<Vec<StoredOpenApiSpec>, OpenApiSpecError> {
        Self::permit(actor, Action::Read(AdminResource::McpOpenapiSpecs), owner)?;
        Ok(self.repo.list(owner).await?)
    }

    async fn refresh(
        &self,
        actor: &Actor,
        id: McpOpenapiSpecId,
        expected_version: u64,
    ) -> Result<StoredOpenApiSpec, OpenApiSpecError> {
        let spec = self.visible(actor, id).await?;
        Self::permit(
            actor,
            Action::Write(AdminResource::McpOpenapiSpecs),
            spec.owner_org,
        )?;
        let url = spec
            .source_url
            .as_deref()
            .and_then(|raw| Url::parse(raw).ok())
            .ok_or(OpenApiSpecError::NoSource)?;
        let content = self.download(spec.owner_org, &url).await?;
        let sha = self.judged(&content)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .refresh(
                &audit,
                id,
                &content,
                sha,
                Timestamp::now(),
                expected_version,
            )
            .await?)
    }

    async fn preview(
        &self,
        actor: &Actor,
        id: McpOpenapiSpecId,
    ) -> Result<Vec<ToolDef>, OpenApiSpecError> {
        let spec = self.visible(actor, id).await?;
        tools_from_document(&spec.content)
    }
}

/// The tools an OpenAPI 3 document generates, one per operation.
pub fn tools_from_document(content: &str) -> Result<Vec<ToolDef>, OpenApiSpecError> {
    let root: Value =
        serde_yaml::from_str(content).map_err(|_| OpenApiSpecError::Invalid("parse"))?;
    let version = root
        .get("openapi")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !version.starts_with("3.") {
        return Err(OpenApiSpecError::Invalid("openapi_version"));
    }
    let paths = root
        .get("paths")
        .and_then(Value::as_object)
        .ok_or(OpenApiSpecError::Invalid("paths"))?;
    let mut tools = Vec::new();
    let mut names = BTreeSet::new();
    for (path, item) in paths {
        for method in METHODS {
            let Some(operation) = item.get(method).and_then(Value::as_object) else {
                continue;
            };
            let name = operation_name(operation, method, path);
            if !names.insert(name.clone()) {
                return Err(OpenApiSpecError::Invalid("duplicate_operation"));
            }
            tools.push(ToolDef {
                name,
                description: operation
                    .get("summary")
                    .or_else(|| operation.get("description"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                input_schema: input_schema(&root, item, operation),
                read_only: false,
            });
        }
    }
    if tools.is_empty() {
        return Err(OpenApiSpecError::Invalid("no_operations"));
    }
    Ok(tools)
}

fn operation_name(operation: &Map<String, Value>, method: &str, path: &str) -> String {
    let raw = operation
        .get("operationId")
        .and_then(Value::as_str)
        .map_or_else(|| format!("{method}_{path}"), str::to_owned);
    let mut name: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    name.truncate(MAX_NAME_LEN);
    name
}

/// Parameters of the path item and the operation (path and query) plus the JSON request body,
/// as one object schema with local references inlined.
fn input_schema(root: &Value, item: &Value, operation: &Map<String, Value>) -> Value {
    let mut properties = Map::new();
    let mut required = Vec::new();
    let shared = item.get("parameters").and_then(Value::as_array);
    let own = operation.get("parameters").and_then(Value::as_array);
    for parameter in shared.into_iter().chain(own).flatten() {
        let parameter = resolve(root, parameter, 0);
        let (Some(name), Some(place)) = (
            parameter.get("name").and_then(Value::as_str),
            parameter.get("in").and_then(Value::as_str),
        ) else {
            continue;
        };
        if place != "path" && place != "query" {
            continue;
        }
        let schema = parameter
            .get("schema")
            .map_or_else(|| json!({}), |schema| resolve(root, schema, 0));
        properties.insert(name.to_owned(), schema);
        if place == "path" || parameter.get("required").and_then(Value::as_bool) == Some(true) {
            required.push(Value::String(name.to_owned()));
        }
    }
    if let Some(body) = operation
        .get("requestBody")
        .map(|body| resolve(root, body, 0))
        .and_then(|body| body.pointer("/content/application~1json/schema").cloned())
    {
        properties.insert("body".to_owned(), resolve(root, &body, 0));
    }
    json!({"type": "object", "properties": properties, "required": required})
}

/// `value` with every local `$ref` replaced by its target; a reference cycle ends in `{}` at the
/// depth limit.
fn resolve(root: &Value, value: &Value, depth: usize) -> Value {
    if depth > MAX_REF_DEPTH {
        return json!({});
    }
    match value {
        Value::Object(map) => {
            if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                return match reference
                    .strip_prefix('#')
                    .and_then(|pointer| root.pointer(pointer))
                {
                    Some(target) => resolve(root, target, depth + 1),
                    None => json!({}),
                };
            }
            Value::Object(
                map.iter()
                    .map(|(key, inner)| (key.clone(), resolve(root, inner, depth + 1)))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|inner| resolve(root, inner, depth + 1))
                .collect(),
        ),
        other => other.clone(),
    }
}
