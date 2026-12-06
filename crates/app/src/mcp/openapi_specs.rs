//! OpenAPI specs behind spec-backed MCP servers (design §8.10.14, §8.10.15): the stored document,
//! its refresh from the address it came from, and the preview of the tools it generates.
//!
//! A document is fetched through the outbound fetcher, which applies the destination policy of the
//! owner's scope (an organization's spec never reaches an internal address) and carries no gateway
//! credential. The stored text is judged before it is stored: it must parse and generate tools.

use std::future::Future;

use jiff::Timestamp;
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, McpOpenapiSpecId, OrgId};
use litellm_domain::mcp::openapi::{OpenApiSpec, SpecError, SpecLimits};
use litellm_domain::mcp::pin::ToolDef;
use litellm_ports::clock::IdGen;
pub use litellm_ports::mcp_server_ops::StoredOpenApiSpec;
use litellm_ports::mcp_server_ops::{OpenApiSpecRepo, OpenApiSpecRepoError};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope};
use litellm_ports::tenancy::Actor;
use sha2::{Digest, Sha256};
use url::Url;

use super::servers::admin_list_reach;
use crate::admin::tenancy::audit_entry;
use crate::platform::allowed;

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

    /// The specs of the caller's visible scope, narrowed to the organization `org` when one is
    /// named.
    fn list(
        &self,
        actor: &Actor,
        org: Option<OrgId>,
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
        download_document(&self.fetcher, owner, url, self.max_bytes).await
    }

    fn judged(&self, content: &str) -> Result<[u8; 32], OpenApiSpecError> {
        judge_document(content, self.max_bytes)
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
        org: Option<OrgId>,
    ) -> Result<Vec<StoredOpenApiSpec>, OpenApiSpecError> {
        let reach = admin_list_reach(actor, AdminResource::McpOpenapiSpecs, org)
            .ok_or(OpenApiSpecError::Forbidden)?;
        Ok(self.repo.list(&reach, org).await?)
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

/// The tools an OpenAPI 3 document generates, one per operation: the bounded parse of the domain,
/// the one implementation the executor shares.
pub fn tools_from_document(content: &str) -> Result<Vec<ToolDef>, OpenApiSpecError> {
    OpenApiSpec::parse(content.as_bytes(), SpecLimits::default())
        .map(|spec| spec.tools())
        .map_err(|error| match error {
            SpecError::TooLarge => OpenApiSpecError::TooLarge,
            other => OpenApiSpecError::Invalid(other.reason()),
        })
}

/// The document at `url`, fetched under the destination policy of the owner's scope and read up
/// to `max_bytes`. The only place a spec address is fetched from: creation, an explicit refresh
/// and the refresh job.
pub async fn download_document<F: DocumentFetcher>(
    fetcher: &F,
    owner: Option<OrgId>,
    url: &Url,
    max_bytes: u64,
) -> Result<String, OpenApiSpecError> {
    let scope = owner.map_or(FetchScope::Platform, FetchScope::Org);
    let document = fetcher.fetch(scope, url, max_bytes).await?;
    String::from_utf8(document.data.to_vec()).map_err(|_| OpenApiSpecError::Invalid("encoding"))
}

/// The digest of a document that fits `max_bytes`, parses and generates tools.
pub fn judge_document(content: &str, max_bytes: u64) -> Result<[u8; 32], OpenApiSpecError> {
    if u64::try_from(content.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(OpenApiSpecError::TooLarge);
    }
    tools_from_document(content)?;
    Ok(Sha256::digest(content.as_bytes()).into())
}
