//! `GeminiAgentsProvider` for the Gemini API (design §8.18, Python reference
//! `litellm/llms/gemini/agents/transformation.py`): `POST /v1beta/agents`, `GET` and `DELETE
//! /v1beta/agents/{id}` and `GET /v1beta/agents/{id}/versions`, authenticated with the
//! deployment's `x-goog-api-key`.
//!
//! The agent id is the adapter's own (`litellm-<ulid>`), never a client's: every tenant of a
//! deployment shares one Gemini project, so a client-chosen id could collide with, or probe for,
//! another tenant's agent. An id, version or page token the upstream answers with is checked
//! before it is kept or followed.

use bytes::Bytes;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, GeminiAgentsProvider, ProviderFuture,
    ProviderResourceRef, ResolvedCredentials, UpstreamError,
};
use litellm_protocol::gemini_agents::{
    Agent, AgentVersion, AgentVersions, CreateRequest, VersionsPage,
};
use serde::Deserialize;
use serde_json::{Map, Value};
use url::Url;

use crate::gemini::GeminiAdapter;
use crate::gemini_files::is_token;
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, malformed, refused};

const AGENTS: &str = "/v1beta/agents";
/// The longest agent id or version id the gateway keeps.
const MAX_ID_BYTES: usize = 63;
/// The longest upstream page token the gateway passes back.
const MAX_PAGE_TOKEN_BYTES: usize = 512;

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// A page token as Gemini issues them: URL-safe characters only, at most
/// [`MAX_PAGE_TOKEN_BYTES`].
fn is_page_token(token: &str) -> bool {
    (1..=MAX_PAGE_TOKEN_BYTES).contains(&token.len())
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'=' | b'.'))
}

fn agent_id(reference: &ProviderResourceRef) -> Result<&str, UpstreamError> {
    let id = reference.expose();
    if is_token(id, MAX_ID_BYTES) {
        Ok(id)
    } else {
        Err(bad_request())
    }
}

fn agent_url(base: &Url, id: &str) -> Url {
    endpoint(base, &format!("{AGENTS}/{id}"), None)
}

/// The agent the upstream answered with; its `id` must be `expected`.
fn agent_of(bytes: &[u8], expected: &str) -> Result<Agent, UpstreamError> {
    let agent: Agent = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    match agent.id.as_deref() {
        Some(id) if id == expected => Ok(agent),
        _ => Err(malformed()),
    }
}

#[derive(Deserialize)]
struct VersionsWire {
    #[serde(default, rename = "agentVersions")]
    versions: Vec<Map<String, Value>>,
    #[serde(default, rename = "nextPageToken")]
    next: Option<String>,
}

/// One version entry: its upstream `name` must be `agents/{agent}/versions/{version}` of the
/// agent asked about; `agent` and `name` are dropped, the gateway rebuilds them with its own id.
fn version_of(mut entry: Map<String, Value>, agent: &str) -> Result<AgentVersion, UpstreamError> {
    let name = entry
        .remove("name")
        .and_then(|name| name.as_str().map(str::to_owned))
        .ok_or_else(malformed)?;
    let version = name
        .strip_prefix(&format!("agents/{agent}/versions/"))
        .filter(|version| is_token(version, MAX_ID_BYTES))
        .ok_or_else(malformed)?
        .to_owned();
    match entry.remove("agent") {
        None => {}
        Some(Value::String(named)) if named == agent => {}
        Some(_) => return Err(malformed()),
    }
    Ok(AgentVersion {
        version,
        extra: entry.into_iter().collect(),
    })
}

fn versions_url(base: &Url, id: &str, page: &VersionsPage) -> Result<Url, UpstreamError> {
    let mut url = endpoint(base, &format!("{AGENTS}/{id}/versions"), None);
    if let Some(token) = &page.page_token
        && !is_page_token(token)
    {
        return Err(bad_request());
    }
    if page.page_size.is_some() || page.page_token.is_some() {
        let mut pairs = url.query_pairs_mut();
        if let Some(size) = page.page_size {
            pairs.append_pair("pageSize", &size.to_string());
        }
        if let Some(token) = &page.page_token {
            pairs.append_pair("pageToken", token);
        }
    }
    Ok(url)
}

impl GeminiAgentsProvider for GeminiAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, CreateRequest>,
    ) -> ProviderFuture<'a, Created<Agent>> {
        Box::pin(self.create_agent(call))
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, Agent> {
        Box::pin(self.get_agent(d, c, agent))
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(self.delete_agent(d, c, agent))
    }

    fn versions_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        agent: &'a ProviderResourceRef,
        page: &'a VersionsPage,
    ) -> ProviderFuture<'a, AgentVersions> {
        Box::pin(self.agent_versions(d, c, agent, page))
    }
}

impl GeminiAdapter {
    async fn create_agent(
        &self,
        call: Call<'_, CreateRequest>,
    ) -> Result<Created<Agent>, UpstreamError> {
        let request = &call.request;
        if request.id.is_some() || request.name.is_some() || !request.extra.is_empty() {
            return Err(bad_request());
        }
        let id = format!(
            "litellm-{}",
            self.sender.deps.ids.ulid().to_string().to_lowercase()
        );
        let Value::Object(mut body) =
            serde_json::to_value(request).map_err(|_| refused(UpstreamErrorClass::Server))?
        else {
            return Err(refused(UpstreamErrorClass::Server));
        };
        body.insert("id".to_owned(), Value::String(id.clone()));
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let attempt = Attempt::of(&call);
        let url = endpoint(attempt.deployment.base_url, AGENTS, None);
        let out = self.sender.request(
            &attempt,
            Method::POST,
            &url,
            Bytes::from(bytes),
            Some(JSON),
            JSON,
        )?;
        let answer = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let view = agent_of(&answer, &id)?;
        Ok(Created {
            reference: ProviderResourceRef::new(id),
            view,
        })
    }

    async fn get_agent(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        agent: &ProviderResourceRef,
    ) -> Result<Agent, UpstreamError> {
        let id = agent_id(agent)?;
        let attempt = Attempt::bare(d, credentials);
        let out = self.sender.request(
            &attempt,
            Method::GET,
            &agent_url(d.base_url, id),
            Bytes::new(),
            None,
            JSON,
        )?;
        let answer = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        agent_of(&answer, id)
    }

    async fn delete_agent(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        agent: &ProviderResourceRef,
    ) -> Result<DeleteOutcome, UpstreamError> {
        let id = agent_id(agent)?;
        let attempt = Attempt::bare(d, credentials);
        let out = self.sender.request(
            &attempt,
            Method::DELETE,
            &agent_url(d.base_url, id),
            Bytes::new(),
            None,
            JSON,
        )?;
        match self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await
        {
            Ok(_) => Ok(DeleteOutcome::Deleted),
            Err(error) if error.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
            Err(error) => Err(error),
        }
    }

    async fn agent_versions(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        agent: &ProviderResourceRef,
        page: &VersionsPage,
    ) -> Result<AgentVersions, UpstreamError> {
        let id = agent_id(agent)?;
        let url = versions_url(d.base_url, id, page)?;
        let attempt = Attempt::bare(d, credentials);
        let out = self
            .sender
            .request(&attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
        let answer = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let wire: VersionsWire = serde_json::from_slice(&answer).map_err(|_| malformed())?;
        if wire
            .next
            .as_deref()
            .is_some_and(|next| !is_page_token(next))
        {
            return Err(malformed());
        }
        let agent_versions = wire
            .versions
            .into_iter()
            .map(|entry| version_of(entry, id))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(AgentVersions {
            agent_versions,
            next_page_token: wire.next,
        })
    }
}
