//! Native model listing of the Gemini API (design §8.4.2.4), per the reference
//! `litellm/llms/gemini/common_utils.py` (`GeminiModelInfo.get_models`): `GET {base}/v1beta/models`
//! with the API key, each `name` listed without its `models/` prefix. The reference prefixes the
//! names with its `gemini/` route; a listed id here is the upstream name, as every lister's is,
//! and the wildcard group adds its own prefix. The reference reads the first page only (50
//! models at the default page size); this lister asks for the largest page and follows
//! `nextPageToken` for at most [`MAX_PAGES`] pages. Vertex AI lists nothing: the reference's
//! `VertexAIModelInfo.get_models` raises `NotImplementedError`.

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Method;
use litellm_ports::provider::{
    DeploymentView, ListedModel, ModelListingProvider, ResolvedCredentials, UpstreamError,
};
use serde::Deserialize;

use crate::gemini::GeminiAdapter;
use crate::{Attempt, JSON, endpoint, malformed};

const MODELS_PATH: &str = "/v1beta/models";
const NAME_PREFIX: &str = "models/";
/// The largest `pageSize` the Gemini API serves.
const PAGE_SIZE: &str = "1000";
/// Most pages read in one listing; a token still present after them ends the listing there.
pub const MAX_PAGES: usize = 10;
/// Largest page body read.
const MAX_PAGE_BYTES: usize = 8 * 1024 * 1024;
/// Longest page token sent back.
const MAX_TOKEN_BYTES: usize = 1024;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Page {
    #[serde(default)]
    models: Vec<Model>,
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
struct Model {
    name: String,
}

/// The models of one page, without their `models/` prefix; a name without it is unreadable.
pub fn listed(bytes: &[u8]) -> Result<(Vec<ListedModel>, Option<String>), UpstreamError> {
    let page: Page = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let models = page
        .models
        .into_iter()
        .map(|model| {
            model
                .name
                .strip_prefix(NAME_PREFIX)
                .filter(|id| !id.is_empty())
                .map(|id| ListedModel {
                    id: id.to_owned(),
                    created: None,
                    owned_by: None,
                })
                .ok_or_else(malformed)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let token = page.next_page_token.filter(|token| !token.is_empty());
    if token
        .as_ref()
        .is_some_and(|token| token.len() > MAX_TOKEN_BYTES)
    {
        return Err(malformed());
    }
    Ok((models, token))
}

impl GeminiAdapter {
    async fn list(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
    ) -> Result<Vec<ListedModel>, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let mut models = Vec::new();
        let mut token: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let mut url = endpoint(d.base_url, MODELS_PATH, None);
            {
                let mut query = url.query_pairs_mut();
                query.append_pair("pageSize", PAGE_SIZE);
                if let Some(token) = &token {
                    query.append_pair("pageToken", token);
                }
            }
            let out = self
                .sender
                .request(&attempt, Method::GET, &url, Bytes::new(), None, JSON)?;
            let bytes = self.sender.exchange(out, &attempt, MAX_PAGE_BYTES).await?;
            let (page, next) = listed(&bytes)?;
            models.extend(page);
            token = next;
            if token.is_none() {
                return Ok(models);
            }
        }
        tracing::warn!(
            pages = MAX_PAGES,
            "gemini_model_listing_stopped_at_the_page_limit"
        );
        Ok(models)
    }
}

impl ModelListingProvider for GeminiAdapter {
    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>> {
        Box::pin(self.list(d, c))
    }
}
