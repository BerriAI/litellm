//! Decisions calls in Rust: the port of `litellm/decisions/call.py`

pub mod types;
pub use litellm_inference::Error;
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

/// A request refused before anything is sent
pub(crate) fn refuse(refusal: DecisionsRefusal) -> Error {
    Error::invalid_request(litellm_llms::ErrorDetail::Decisions(refusal))
}
