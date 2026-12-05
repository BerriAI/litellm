//! `ModelListingProvider` on Anthropic's `GET /v1/models` (design §8.4.2.4), as the reference
//! lists them (`AnthropicModelInfo._list_models`, `a713ed6bab:litellm/llms/anthropic/common_utils.py`):
//! the deployment's own `anthropic-version`, allowed betas and credential, one page after another
//! by `after_id` while `has_more` names a `last_id`, at most `MAX_PAGES` pages; a list that does
//! not end within them is an error, never a partial list. The ids are the upstream's own, without
//! the reference's `anthropic/` prefix: the discovery job checks them as untrusted data and the
//! wildcard group adds its own prefix.

use std::time::Instant;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use litellm_domain::router::Timeouts;
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::provider::{
    DeploymentView, ListedModel, ModelListingProvider, ResolvedCredentials, UpstreamError,
};
use serde::Deserialize;

use crate::{AnthropicAdapter, Attempt, endpoint, malformed};

/// Most pages one listing reads (the reference's `_MODEL_LIST_PAGE_CAP`).
const MAX_PAGES: usize = 20;
/// Largest page body read.
const MAX_PAGE_BYTES: usize = 1024 * 1024;
const MODELS_PATH: &str = "/v1/models";
const AFTER_ID: &str = "after_id";
const JSON: &str = "application/json";

#[derive(Deserialize)]
struct Page {
    #[serde(default)]
    data: Vec<Entry>,
    #[serde(default)]
    has_more: bool,
    #[serde(default)]
    last_id: Option<String>,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    #[serde(default)]
    created_at: Option<String>,
}

impl Entry {
    fn into_listed(self) -> ListedModel {
        ListedModel {
            created: self
                .created_at
                .and_then(|stamp| stamp.parse::<jiff::Timestamp>().ok())
                .map(|at| at.as_second()),
            id: self.id,
            owned_by: None,
        }
    }
}

impl AnthropicAdapter {
    async fn list(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
    ) -> Result<Vec<ListedModel>, UpstreamError> {
        let timeouts = Timeouts::default();
        let started = Instant::now();
        let attempt = Attempt {
            deployment: d,
            credentials,
            timeouts,
            request_budget: started
                .checked_add(timeouts.total_non_stream)
                .unwrap_or(started),
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
            client_beta: None,
        };
        let mut models = Vec::new();
        let mut after: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let page = self.page(&attempt, after.as_deref()).await?;
            models.extend(page.data.into_iter().map(Entry::into_listed));
            match (page.has_more, page.last_id) {
                (true, Some(last)) => after = Some(last),
                _ => return Ok(models),
            }
        }
        tracing::warn!(deployment = %d.row.id, pages = MAX_PAGES, "anthropic_model_list_did_not_end");
        Err(malformed())
    }

    /// One page of the list, after the model `after` when one is given.
    async fn page(
        &self,
        attempt: &Attempt<'_>,
        after: Option<&str>,
    ) -> Result<Page, UpstreamError> {
        let mut url = endpoint(attempt.deployment.base_url, MODELS_PATH);
        if let Some(after) = after {
            url.query_pairs_mut().append_pair(AFTER_ID, after);
        }
        let mut headers = self.headers(attempt)?;
        headers.insert(ACCEPT, HeaderValue::from_static(JSON));
        let out = self.sender.request(
            attempt.deployment,
            attempt.route,
            Method::GET,
            &url,
            headers,
            Bytes::new(),
        )?;
        let bytes = self.exchange(out, attempt, MAX_PAGE_BYTES).await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }
}

impl ModelListingProvider for AnthropicAdapter {
    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>> {
        Box::pin(self.list(d, c))
    }
}
