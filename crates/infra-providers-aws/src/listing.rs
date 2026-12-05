//! `ModelListingProvider` on the Bedrock control plane (design §8.4.2.4), as the reference lists
//! the models (`BedrockModelLister.invocable_model_ids`,
//! `a713ed6bab:litellm/llms/bedrock/model_listing.py`): the on-demand foundation models
//! (`GET /foundation-models?byInferenceType=ON_DEMAND`) and the active system-defined inference
//! profiles (`GET /inference-profiles?maxResults=1000&typeEquals=SYSTEM_DEFINED`, followed by
//! `nextToken`, at most `MAX_PROFILE_PAGES` pages; a list that does not end within them is an
//! error, never a partial list), once each and in id order.
//!
//! The control-plane URL is derived from the deployment's runtime endpoint (`control_url`), as
//! the batch jobs derive it, so an organization's deployment reaches only the official
//! `bedrock.<region>` host of the region its endpoint names. Each request is signed for that
//! region, or carries the deployment's Bedrock API key, under the credential rules of every
//! other Bedrock call: an organization's deployment without a credential is refused.

use std::collections::BTreeSet;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Method;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    DeploymentView, ListedModel, ModelListingProvider, ResolvedCredentials, UpstreamError,
};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use url::Url;

use crate::batches::control_url;
use crate::transport::{ACCEPT_JSON, Attempt, SERVICE, Wire};
use crate::{BedrockAdapter, malformed, refused};

const FOUNDATION_MODELS_PATH: &str = "/foundation-models";
const INFERENCE_PROFILES_PATH: &str = "/inference-profiles";
/// The reference's `INFERENCE_PROFILES_PAGE_SIZE`.
const PROFILES_PAGE_SIZE: &str = "1000";
/// The reference's `INFERENCE_PROFILES_PAGE_CAP`.
const MAX_PROFILE_PAGES: usize = 20;
/// Largest page body read.
const MAX_PAGE_BYTES: usize = 8 * 1024 * 1024;
const ACTIVE: &str = "ACTIVE";

#[derive(Deserialize)]
struct FoundationModels {
    #[serde(default, rename = "modelSummaries")]
    summaries: Vec<FoundationModel>,
}

#[derive(Deserialize)]
struct FoundationModel {
    #[serde(rename = "modelId")]
    id: String,
}

#[derive(Deserialize)]
struct Profiles {
    #[serde(default, rename = "inferenceProfileSummaries")]
    summaries: Vec<Profile>,
    #[serde(default, rename = "nextToken")]
    next_token: Option<String>,
}

#[derive(Deserialize)]
struct Profile {
    #[serde(rename = "inferenceProfileId")]
    id: String,
    status: String,
}

impl BedrockAdapter {
    async fn list(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
    ) -> Result<Vec<ListedModel>, UpstreamError> {
        let attempt = Attempt::bare(d, credentials);
        let mut ids = self.active_profiles(&attempt).await?;
        let models: FoundationModels = self
            .control_get(
                &attempt,
                FOUNDATION_MODELS_PATH,
                &[("byInferenceType", "ON_DEMAND")],
            )
            .await?;
        ids.extend(models.summaries.into_iter().map(|model| model.id));
        Ok(ids
            .into_iter()
            .map(|id| ListedModel {
                id,
                created: None,
                owned_by: None,
            })
            .collect())
    }

    /// The ids of the active system-defined inference profiles, every page of them.
    async fn active_profiles(
        &self,
        attempt: &Attempt<'_>,
    ) -> Result<BTreeSet<String>, UpstreamError> {
        let mut ids = BTreeSet::new();
        let mut next: Option<String> = None;
        for _ in 0..MAX_PROFILE_PAGES {
            let mut query = vec![
                ("maxResults", PROFILES_PAGE_SIZE),
                ("typeEquals", "SYSTEM_DEFINED"),
            ];
            if let Some(token) = next.as_deref() {
                query.push(("nextToken", token));
            }
            let page: Profiles = self
                .control_get(attempt, INFERENCE_PROFILES_PATH, &query)
                .await?;
            ids.extend(
                page.summaries
                    .into_iter()
                    .filter(|profile| profile.status == ACTIVE)
                    .map(|profile| profile.id),
            );
            match page.next_token {
                Some(token) => next = Some(token),
                None => return Ok(ids),
            }
        }
        tracing::warn!(
            deployment = %attempt.deployment.row.id,
            pages = MAX_PROFILE_PAGES,
            "bedrock_inference_profile_list_did_not_end"
        );
        Err(malformed())
    }

    /// One signed GET of `path` on the control plane with `query`, read as `T`.
    async fn control_get<T: DeserializeOwned>(
        &self,
        attempt: &Attempt<'_>,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<T, UpstreamError> {
        let url = control_url(attempt.deployment.base_url, path)?;
        let mut url = Url::parse(&url).map_err(|_| refused(UpstreamErrorClass::Server))?;
        url.query_pairs_mut().extend_pairs(query);
        let wire = Wire {
            method: Method::GET,
            content_type: None,
            accept: ACCEPT_JSON,
            target: None,
            extra_headers: Vec::new(),
        };
        let out = self
            .outbound_wire(attempt, url.as_str(), SERVICE, "", Bytes::new(), wire)
            .await?;
        let bytes = self.exchange(out, attempt, MAX_PAGE_BYTES).await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }
}

impl ModelListingProvider for BedrockAdapter {
    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>> {
        Box::pin(self.list(d, c))
    }
}
