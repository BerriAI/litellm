//! One inference call from its body to its response. A route declares what it is as an
//! [`Endpoint`], and [`run`] serves it with the host's callback hooks around it (`hooks.rs`): the
//! model its body names goes through router-core, the hooks hear the outcome that served it, the
//! route renders it, and a call that ends on an error is answered in the route's error format.

use std::{marker::PhantomData, sync::Arc, time::Duration};

use axum::{
    extract::FromRequestParts,
    http::{HeaderMap, header::USER_AGENT, request::Parts},
    response::Response,
};
use litellm_core_utils::get_llm_provider_logic::LlmProviders;
use litellm_gateway_auth::Authenticated;
use litellm_llms_types::formats::chat_completions::ChatCompletionsUsage;
use litellm_python_compat::unicode::decode_latin1;
use litellm_router_core::{Deployment, Op, parse_model_name};
use serde_json::{Map, Value};

use crate::{
    CallType, Ended, Error, Gateway, RequestId,
    decisions_error::DecisionsFailure,
    error::ErrorFormat,
    headers::Routing,
    hooks::{self, HeldStream, ServedBy},
    model_restamp::ReportedModel,
    record::{self, CallFailure, ErrorResponse},
    request,
    routing::{self, Host, RouteAttempt},
    stream_event::Counts,
};

/// One request to an inference route, apart from its body.
pub struct Call<H: Host> {
    pub(crate) gateway: Arc<Gateway<H>>,
    pub(crate) identity: Authenticated<H::Rows>,
    pub(crate) headers: HeaderMap,
    /// The client headers every attempt sends on to its provider, `None` when it sends none.
    pub(crate) forwarded_headers: Option<Map<String, Value>>,
    pub(crate) request_id: Option<String>,
    /// The `x-litellm-call-id` the gateway's call id layer resolved, `None` on a router that does
    /// not wear it.
    pub(crate) call_id: Option<String>,
}

impl<H: Host> FromRequestParts<Arc<Gateway<H>>> for Call<H> {
    type Rejection = litellm_gateway_auth::Error;

    async fn from_request_parts(
        parts: &mut Parts,
        gateway: &Arc<Gateway<H>>,
    ) -> Result<Self, Self::Rejection> {
        let identity = Authenticated::from_request_parts(parts, gateway).await?;
        let Ok(RequestId(request_id)) = RequestId::from_request_parts(parts, gateway).await;
        let call_id = parts
            .extensions
            .get::<tower_http::request_id::RequestId>()
            .and_then(|id| id.header_value().to_str().ok())
            .map(str::to_owned);
        Ok(Self {
            gateway: gateway.clone(),
            identity,
            headers: parts.headers.clone(),
            forwarded_headers: gateway.forwarded_client_headers(parts),
            request_id,
            call_id,
        })
    }
}

/// What a route says about itself, next to the attempt it runs for the router.
pub(crate) trait Endpoint: RouteAttempt {
    const CALL_TYPE: CallType;
    const OP: Op;
    /// The path an unknown model is reported under.
    const PATH: &'static str;
    const ERRORS: ErrorFormat;

    /// Those counts as Python's litellm `Usage`, `None` for a route that counts no tokens.
    fn usage(counts: Counts) -> Option<ChatCompletionsUsage>;

    /// The usage a complete output is logged with: its counts, unless the route's own usage says
    /// more than they do.
    fn output_usage(output: &Self::Output) -> Option<ChatCompletionsUsage> {
        Self::counts(output).and_then(Self::usage)
    }

    /// The base a complete output is told to have come from when its deployment names none.
    fn api_base(output: &Self::Output) -> Option<String> {
        let _ = output;
        None
    }

    /// The provider's id for a complete output's response.
    fn response_id(output: &Self::Output) -> Option<String>;

    /// Keeps in the call's record what its logging payload's `response` is built from of the
    /// complete output that served it. A route whose payload logs no response keeps nothing.
    fn keep_output(output: &Self::Output) {
        let _ = output;
    }

    /// Whether a call of this route with `body` runs under a deployment's stream timeout.
    fn is_streaming(body: &Map<String, Value>) -> bool {
        routing::is_stream_requested(body)
    }

    /// The process `request_timeout` a call of this route to deployment `deployment_id` reads
    /// after the router's timeout, `None` for a route that reads none.
    fn configured_timeout<H: Host>(gateway: &Gateway<H>, deployment_id: &str) -> Option<Duration> {
        let _ = (gateway, deployment_id);
        None
    }

    /// The output that served the call as the response the client reads.
    fn render(output: Self::Output, reported: ReportedModel<'_>) -> Result<Response, Error>;
}

/// Serves `body` as one call of the route `build` makes of it. A body that could not be read is
/// answered here too, so it is told in the route's error format and ends as any other failure.
pub(crate) async fn run<H, E, B>(
    call: &Call<H>,
    body: Result<Map<String, Value>, Error>,
    build: B,
) -> Response
where
    H: Host,
    E: Endpoint,
    B: FnOnce(Map<String, Value>) -> Result<E, Error>,
{
    let (gateway, identity) = (&*call.gateway, &call.identity);
    let serve = |hooks: Arc<H::Hooks>, body: Map<String, Value>| async move {
        let model = request::model(&body)?.to_owned();
        let streamed = E::is_streaming(&body);
        record::write(|entries| entries.stream_timeout = streamed);
        let _charged_if_dropped = ChargedIfDropped::<H, E> {
            gateway,
            hooks: hooks.clone(),
            streamed,
            endpoint: PhantomData,
        };
        let endpoint = build(body)?;
        let routed = routing::call(gateway, identity, E::OP, E::PATH, &model, &endpoint).await?;
        let routing = Routing::from_routed(&routed);
        let reported = ReportedModel::of(&model, &routed);
        let (mut output, recorded) = routed.output.response;
        let mut deployment = routing::served_deployment(
            gateway,
            &recorded.deployment,
            streamed,
            E::configured_timeout(gateway, &recorded.deployment.id),
        );
        deployment.api_base = deployment.api_base.or_else(|| E::api_base(&output));
        let served = ServedBy {
            deployment: recorded.deployment.clone(),
            model_group: routed.model_group,
        };
        let stream = E::stream_chunks(&mut output).is_some();
        record::write(|entries| {
            entries.record_routing(routing, Some(deployment), recorded);
            if stream {
                entries.stream_response = true;
            }
        });
        let post_call = hooks::post_call::<E, _>(&hooks, &mut output, served).await?;
        Ok(post_call.respond(E::render(output, reported)?))
    };
    record::write(|entries| {
        entries.call_type = Some(E::CALL_TYPE);
        if let Some(call_id) = &call.call_id {
            entries.call_id = Some(call_id.clone());
        }
        entries.user_agent = call
            .headers
            .get(USER_AGENT)
            .map(|agent| decode_latin1(agent.as_bytes()));
    });
    let raised = |ended: &mut Ended| record_call_failure::<H, E>(gateway, ended);
    hooks::around(gateway, identity, body, serve, raised)
        .await
        .unwrap_or_else(|ended| ended.response(E::ERRORS, call.request_id.as_deref()))
}

/// How the call of route `E` that `ended` failed, as the exception Python raises for it. How it
/// is responded to goes into the call's record here, since only the response reads that.
fn record_call_failure<H: Host, E: Endpoint>(
    gateway: &Gateway<H>,
    ended: &mut Ended,
) -> CallFailure {
    let mut routing = ended.routing.take();
    let raised_on = ended.raised_on.as_deref();
    let mut error = error_response::<H, E>(gateway, raised_on, &ended.error);
    let provider = failed_provider(gateway, raised_on);
    let failure = CallFailure::from_error(&ended.error, provider.as_deref(), error.timeout);
    if E::ERRORS == ErrorFormat::Decisions
        && let Some(answer) = DecisionsFailure::of(&ended.error, provider.as_deref(), &failure)
    {
        error.status = answer.status.as_u16();
        ended.decisions = Some(Box::new(answer));
    }
    if E::ERRORS == ErrorFormat::Decisions
        && matches!(&*ended.error, Error::Refused(refusal) if !refusal.at_authentication)
        && let Some(deployment) = sole_deployment(gateway)
    {
        routing = Some(Routing::failed_on(&deployment.id));
        error.model = Some(deployment.params.model.clone());
    }
    record::write(|entries| entries.respond_with_error(routing, error));
    failure
}

/// Charges a call dropped while `routing::call` holds its stream, or before `hooks::post_call`
/// watches the stream the hold committed, as served with what was read of the stream. A call
/// that ends any other way left no held stream in its record, so this does nothing then.
struct ChargedIfDropped<'a, H: Host, E: Endpoint> {
    gateway: &'a Gateway<H>,
    hooks: Arc<H::Hooks>,
    streamed: bool,
    endpoint: PhantomData<fn() -> E>,
}

impl<H: Host, E: Endpoint> Drop for ChargedIfDropped<'_, H, E> {
    fn drop(&mut self) {
        let Some(held) = record::write(|entries| entries.held.take())
            .flatten()
            .filter(HeldStream::read)
        else {
            return;
        };
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let gateway = self.gateway;
        let deployment = held.deployment();
        let served_deployment = routing::served_deployment(
            gateway,
            deployment,
            self.streamed,
            E::configured_timeout(gateway, &deployment.id),
        );
        let charge = held.charge(self.hooks.clone(), E::usage, served_deployment);
        litellm_call_scope::spawn_in_call_on(&runtime, charge);
    }
}

/// How a call of the route `E` that ended on `error` is responded to, `raised_on` naming the
/// deployment whose attempt raised it.
fn error_response<H: Host, E: Endpoint>(
    gateway: &Gateway<H>,
    raised_on: Option<&str>,
    error: &Error,
) -> ErrorResponse {
    let streamed = record::read(|entries| entries.stream_timeout).unwrap_or(false);
    let deployment = raised_on
        .filter(|_| error.raised_by_provider())
        .and_then(|deployment_id| gateway.router.registry().deployment(deployment_id))
        .map(|deployment| {
            routing::served_deployment(
                gateway,
                &deployment,
                streamed,
                E::configured_timeout(gateway, &deployment.id),
            )
        });
    ErrorResponse {
        status: error.status().as_u16(),
        in_handler: error.in_handler(),
        timeout: deployment
            .as_ref()
            .and_then(|deployment| deployment.timeout),
        model: deployment.map(|deployment| deployment.model),
        provider_headers: error.provider_headers(),
    }
}

/// The deployment a call refused before routing names, when its model group has only one, as
/// `_deployment_attribution_for_model_group` reads it.
fn sole_deployment<H: Host>(gateway: &Gateway<H>) -> Option<Arc<Deployment>> {
    let model = record::read(|entries| entries.model().map(str::to_owned)).flatten()?;
    let registry = gateway.router.registry();
    let group = registry.alias_of(&model).unwrap_or(&model);
    match registry.group(group)?.as_slice() {
        [deployment] => Some(deployment.clone()),
        _ => None,
    }
}

/// The provider the exception a failed call raised names: the provider of the deployment whose
/// attempt raised it, else the one the call's model resolves to as [`rate_limited_provider`]
/// resolves it.
fn failed_provider<H: Host>(gateway: &Gateway<H>, raised_on: Option<&str>) -> Option<String> {
    let registry = gateway.router.registry();
    if let Some(deployment) = raised_on.and_then(|id| registry.deployment(id)) {
        return Some(deployment.provider().to_owned());
    }
    let model = record::read(|entries| entries.model().map(str::to_owned)).flatten()?;
    let cost_map = gateway.cost_map();
    let is_provider = |name: &str| {
        name.parse::<LlmProviders>().is_ok()
            || cost_map.catalog().served_entries().any(|(_, fields)| {
                fields.get("litellm_provider").and_then(Value::as_str) == Some(name)
            })
    };
    rate_limited_provider(&model, is_provider, |group| {
        let group = registry.group(group)?;
        group
            .first()
            .map(|deployment| deployment.provider().to_owned())
    })
}

/// The provider `resolve_llm_provider_for_rate_limit` resolves `model` to for a limiter's
/// refusal: the model's prefix when `get_llm_provider` knows it as a provider, else the provider
/// of the first deployment of the model group it names.
fn rate_limited_provider(
    model: &str,
    is_provider: impl Fn(&str) -> bool,
    group_provider: impl FnOnce(&str) -> Option<String>,
) -> Option<String> {
    match parse_model_name(model, is_provider) {
        (Some(provider), _) => Some(provider.to_owned()),
        (None, group) => group_provider(group),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::a_provider_prefix("anthropic/claude-sonnet-4-5", Some("anthropic"))]
    #[case::a_group_whose_prefix_is_no_provider("team/claude", Some("bedrock"))]
    #[case::a_bare_group("claude", Some("bedrock"))]
    #[case::an_unknown_model("team/unknown", None)]
    fn a_refused_model_names_its_prefix_only_when_it_is_a_provider(
        #[case] model: &str,
        #[case] provider: Option<&str>,
    ) {
        let resolved = rate_limited_provider(
            model,
            |name| name == "anthropic" || name == "bedrock",
            |group| matches!(group, "team/claude" | "claude").then(|| "bedrock".to_owned()),
        );
        assert_eq!(resolved.as_deref(), provider);
    }
}
