//! Decisions calls in Rust: the port of `litellm/decisions/call.py`

pub mod types;
pub use litellm_inference::Error;
pub use pricing::has_price;
pub use provider::DecisionsProvider;

mod handler;
mod images;
mod prepare;
mod pricing;
mod provider;
#[cfg(test)]
mod test_support;
mod validate;

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_cost::candidates::TokenPricing;
use litellm_host::interceptors::Interceptors;
use litellm_host::observation::ObservationSender;
use litellm_http::media::MediaFetcher;
use litellm_llms::base_llm::decisions::error::DecisionsRefusal;
use litellm_secrets::source::SecretSource;

use crate::types::{DecisionsReply, DecisionsRequest};

/// The Decisions route: checks a call, sends it to its provider, and answers in the caller's
/// format
#[derive(Clone)]
pub struct DecisionsRoute {
    http: litellm_http::Client,
    media: MediaFetcher,
    secrets: Arc<dyn SecretSource>,
    pricing: Option<Arc<dyn TokenPricing>>,
}

impl DecisionsRoute {
    pub fn new(
        http: litellm_http::Client,
        media: MediaFetcher,
        secrets: Arc<dyn SecretSource>,
    ) -> Self {
        Self {
            http,
            media,
            secrets,
            pricing: None,
        }
    }

    pub fn with_pricing(self, pricing: Arc<dyn TokenPricing>) -> Self {
        Self {
            pricing: Some(pricing),
            ..self
        }
    }

    pub async fn execute(
        &self,
        request: DecisionsRequest,
        interceptors: &impl Interceptors<Error>,
        observers: Option<ObservationSender>,
    ) -> Result<DecisionsReply, Error> {
        litellm_host::lifecycle::observe_unary(
            observers.clone(),
            self.run(request, interceptors, observers.as_ref()),
        )
        .await
    }

    #[tracing::instrument(name = "litellm.route", skip_all, fields(
        route = "decisions",
        model = request.model,
        provider,
        resolved_model,
        stream = false,
        outcome
    ))]
    async fn run(
        &self,
        request: DecisionsRequest,
        interceptors: &impl Interceptors<Error>,
        observers: Option<&ObservationSender>,
    ) -> Result<DecisionsReply, Error> {
        let run: BoxFuture<'_, Result<DecisionsReply, Error>> = Box::pin(async {
            let (provider, upstream_model) = prepare::provider(&request)?;
            let secrets = self.secrets.resolve(&provider.secret_names()).await?;
            let call = prepare::prepare(request, provider, upstream_model, &*secrets)?;
            litellm_inference::diagnostic::record_provider(&call.model, call.provider_name());
            let call = images::checked(call, &self.media).await?;
            handler::send(
                &self.http,
                interceptors,
                observers,
                self.pricing.as_deref(),
                call,
            )
            .await
        });
        litellm_inference::diagnostic::unary(run).await
    }
}

/// Whether the route serves a call to `model` itself, the decision it declines an unported
/// provider by, so a host can hand such a call to Python before it is made
pub fn serves(model: &str, custom_llm_provider: Option<&str>) -> bool {
    prepare::ported(model, custom_llm_provider).is_ok()
}

/// Whether Python may sign a call to `model` with no `api_key` of its own by a credential it
/// mints and the route does not: OpenAI's through workload identity federation, Azure's through
/// Entra ID, Databricks' through OAuth and a Strands Decider runtime's through SigV4
pub fn mints_credential(model: &str, custom_llm_provider: Option<&str>) -> bool {
    prepare::ported(model, custom_llm_provider).is_ok_and(|(provider, _)| {
        matches!(
            provider,
            DecisionsProvider::OpenAi
                | DecisionsProvider::Azure
                | DecisionsProvider::AzureAi
                | DecisionsProvider::Databricks
                | DecisionsProvider::StrandsDecider
        )
    })
}

/// A request refused before anything is sent
pub(crate) fn refuse(refusal: DecisionsRefusal) -> Error {
    Error::invalid_request(litellm_llms::ErrorDetail::Decisions(refusal))
}
