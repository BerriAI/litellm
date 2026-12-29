//! `POST /v1/messages`, as the Python proxy's `anthropic_response` serves it.

use std::{borrow::Cow, time::Duration};

use axum::{Json, body::Bytes, http::HeaderMap, response::Response};
use futures_util::StreamExt;
use litellm_cache_response::CachePolicy;
use litellm_config::Spelled;
use litellm_framer::sse;
use litellm_host::call::CallOutput;
use litellm_host_http::Sse;
use litellm_inference_messages::{
    MessagesBody, MessagesCall, MessagesRoute, MessagesSettings, MessagesShaping, VertexShaping,
    messages_body, route::Messages,
};
use litellm_llms::anthropic::model_capabilities::{
    messages_model_info, messages_route_capabilities,
};
use litellm_llms::prompt_cache::{CacheLimits, Policy};
use litellm_llms::vertex_ai::common_utils::supported_regions;
use litellm_llms_types::formats::chat_completions::ChatCompletionsUsage;
use litellm_llms_types::formats::messages::{
    MessagesOptionalParams,
    streaming::{MessagesStreamEvent, MessagesStreamUsage},
};
use litellm_llms_types::headers::{ProviderSpecificHeader, ProviderSpecificHeaders};
use litellm_model_catalog::{Catalog, Model};
use litellm_python_compat::{flags::lax_bool, json::from_json};
use litellm_router_core::{Attempt, Deployment, Op};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    CallType, Checked, Error, Gateway, JsonObject,
    call_controls::{self, CallControls},
    default_caching::DefaultCaching,
    error::ErrorFormat,
    latest_alias,
    model_restamp::{ReportedModel, Stamp},
    observed_stream::ObservedStream,
    pricing,
    record::{self, Recorder, ServedMessage},
    routing::{self, Host, Prompt, RouteAttempt, RouteChunks},
    serve::{self, Call, Endpoint},
    stream_event::{Counts, Kind, Reading},
    stream_outcome::{self, RouteOutput, Streamed},
};

/// Client headers Python forwards to Anthropic-speaking providers on every call.
const ANTHROPIC_API_HEADERS: [&str; 2] = ["anthropic-version", "anthropic-beta"];
const OPENROUTER_API_HEADERS: [&str; 2] = [
    "x-openrouter-metadata",
    "x-openrouter-experimental-metadata",
];
const ANTHROPIC_API_HEADER_PROVIDERS: &str =
    "anthropic,bedrock,bedrock_mantle,vertex_ai,azure_ai,openrouter,deepseek";
const TOOLS: &str = "tools";
const VERTEX_AI: &str = "vertex_ai";
/// The keys a request sets its own messages settings by. Python reads them from the call's kwargs
/// and never sends them on.
pub const REQUEST_SETTINGS: [&str; 2] = ["drop_params", "additional_drop_params"];
/// The keys a request names its end user by that the proxy reads and never sends on.
pub const END_USER_KEYS: [&str; 3] = ["user", "litellm_metadata", "safety_identifier"];
/// Python's `INCLUDE_COST_IN_STREAMING_USAGE_HEADER`, which asks for `usage.cost` on the call's stream.
pub const INCLUDE_COST_HEADER: &str = "x-litellm-include-cost-in-streaming-usage";

pub async fn create<H: Host>(Checked { call, body }: Checked<H, JsonObject>) -> Response {
    let body = body.map(|JsonObject(mut body)| {
        if let Some(Value::Object(metadata)) = body.get_mut("metadata") {
            record::name_session(&call.headers, metadata);
        }
        let max_base64_length = call.gateway.max_base64_length_for_logging;
        let controls = CallControls::of(&call.headers, &body);
        record::write(|entries| {
            entries.controls = controls;
            entries
                .logged_request
                .record_request_body(&body, max_base64_length)
        });
        body
    });
    serve::run(&call, body, |body| MessagesAttempt::new(&call, body)).await
}

/// Where a Messages stream names its model: the `message_start` event, the first one that is
/// not a `ping`, as `AnthropicStreamModelRestamper` reads it. The event is edited as the JSON
/// object it was sent as, so its other fields keep their values and their order.
fn message_start(data: &str, model: &str) -> Stamp {
    let Ok(mut event) = serde_json::from_str::<Map<String, Value>>(data) else {
        return Stamp::Never;
    };
    match event.get("type").and_then(Value::as_str) {
        Some("ping") => return Stamp::Later,
        Some("message_start") => {}
        _ => return Stamp::Never,
    }
    let Some(Value::Object(message)) = event.get_mut("message") else {
        return Stamp::Never;
    };
    if message.get("model").and_then(Value::as_str) == Some(model) {
        return Stamp::Never;
    }
    message.insert("model".to_owned(), Value::from(model));
    Stamp::Now(Value::Object(event).to_string())
}

struct MessagesAttempt<'a, H> {
    gateway: &'a Gateway<H>,
    route: MessagesRoute,
    body: Map<String, Value>,
    headers: &'a HeaderMap,
    forwarded_headers: Option<&'a Map<String, Value>>,
    policy: CachePolicy,
}

impl<'a, H: Host> MessagesAttempt<'a, H> {
    fn new(call: &'a Call<H>, body: Map<String, Value>) -> Result<Self, Error> {
        let gateway = &*call.gateway;
        let (body, cache_options) = crate::caching::prepare(&call.identity, &call.headers, body)?;
        let route = gateway.messages.clone();
        let route = match gateway.cache.as_ref().filter(|cache| cache.takes(&body)) {
            Some(cache) => route.with_cache(litellm_cache_response::ScopedCache::new(
                cache.service.clone(),
                cache_options.scope,
            )),
            None => route,
        };
        Ok(Self {
            gateway,
            route,
            body,
            headers: &call.headers,
            forwarded_headers: call.forwarded_headers.as_ref(),
            policy: cache_options.policy,
        })
    }
}

impl<H: Host> Endpoint for MessagesAttempt<'_, H> {
    const CALL_TYPE: CallType = CallType::AnthropicMessages;
    const OP: Op = Op::ANTHROPIC_MESSAGES;
    const PATH: &'static str = "/v1/messages";
    const ERRORS: ErrorFormat = ErrorFormat::Anthropic;

    fn usage(counts: Counts) -> Option<ChatCompletionsUsage> {
        Some(counts.messages_usage())
    }

    fn response_id(ran: &Self::Output) -> Option<String> {
        match ran {
            RouteOutput::Complete(MessagesBody::Message(message)) => Some(message.id.clone()),
            RouteOutput::Complete(MessagesBody::Unchecked(fields)) => {
                fields.get("id").and_then(Value::as_str).map(str::to_owned)
            }
            RouteOutput::Stream { .. } => None,
        }
    }

    fn configured_timeout<G: Host>(gateway: &Gateway<G>, _: &str) -> Option<Duration> {
        gateway.messages_settings.request_timeout()
    }

    fn keep_output(ran: &Self::Output) {
        let body = match ran {
            RouteOutput::Complete(MessagesBody::Message(message)) => {
                match serde_json::to_value(message) {
                    Ok(Value::Object(body)) => body,
                    _ => return,
                }
            }
            RouteOutput::Complete(MessagesBody::Unchecked(fields)) => fields.clone(),
            RouteOutput::Stream { .. } => return,
        };
        record::write(|entries| entries.served_message = Some(ServedMessage::Complete(body)));
    }

    fn render(ran: Self::Output, reported: ReportedModel<'_>) -> Result<Response, Error> {
        let stream =
            Sse::<Messages, _, _>::new(Json, |error| Bytes::from(Error::from(error).sse_frame()));
        let ran = reported.restamp(ran, message_start);
        Ok(litellm_host_http::render(
            stream,
            stream_outcome::bytes(ran),
        )?)
    }
}

impl<H: Host> RouteAttempt for MessagesAttempt<'_, H> {
    type Output = Streamed<Messages>;

    fn prompt(&self) -> Option<Prompt<'_>> {
        Some(Prompt::Messages(&self.body))
    }

    async fn run(&self, attempt: &Attempt) -> Result<Self::Output, Error> {
        let cost_map = self.gateway.cost_map();
        let called = latest_alias::resolved(&attempt.deployment, cost_map.catalog());
        if let Cow::Owned(target) = &called {
            record::alias_target(target.served_model().model);
        }
        let deployment = &*called;
        let mut shaping = shaping(
            deployment,
            cost_map.catalog(),
            &self.gateway.messages_settings,
        );
        let default_caching = self.gateway.default_caching.as_ref().and_then(|defaults| {
            defaults.for_deployment(deployment, |model| {
                model_row(model, Some(deployment.provider()), cost_map.catalog())
            })
        });
        shaping.settings.pricing = pricing::priced_as(
            deployment,
            cost_map.catalog(),
            self.gateway.secrets.as_ref(),
        )
        .await?;
        let body = routing::attempt_body(&self.body, attempt);
        let body = match self.gateway.modify_params {
            true => with_clamped_max_tokens(body, deployment, cost_map.catalog()),
            false => body,
        };
        let requested = record::read(|entries| entries.controls.timeouts).unwrap_or_default();
        let streamed = <Self as Endpoint>::is_streaming(&self.body);
        let configured = shaping.settings.request_timeout();
        let named =
            routing::named_timeout(deployment, requested, attempt.timeout, streamed, configured);
        record::write(|entries| entries.timed_by_caller = named.is_some());
        let call = MessagesCall {
            timeout: routing::timeout(deployment, requested, attempt.timeout, streamed, configured),
            extra_headers: self.forwarded_headers.cloned(),
            ..project(
                deployment,
                shaping,
                default_caching,
                body,
                self.headers,
                self.gateway.max_base64_length_for_logging,
            )?
        };
        let machine = self.route.clone().machine(call, self.policy);
        let ran = litellm_host_http::run(machine, (), Recorder, None).await?;
        Ok(match ran {
            CallOutput::Complete(body) => RouteOutput::Complete(body),
            CallOutput::Stream { head, chunks } => {
                record::stream_head(head.headers.clone());
                RouteOutput::Stream {
                    head,
                    chunks: Box::new(ObservedStream::new(sse::blocks(chunks).boxed(), read_event)),
                }
            }
        })
    }

    fn counts(ran: &Self::Output) -> Option<Counts> {
        counts(ran)
    }

    fn stream_chunks(ran: &mut Self::Output) -> Option<&mut RouteChunks> {
        match ran {
            RouteOutput::Stream { chunks, .. } => Some(chunks.as_mut()),
            RouteOutput::Complete(_) => None,
        }
    }

    fn stream_response_id(data: &str) -> Option<String> {
        match serde_json::from_str(data) {
            Ok(MessagesStreamEvent::MessageStart { message }) => message.id,
            _ => None,
        }
    }

    fn keep_event(data: &str) {
        record::write(|entries| ServedMessage::see(&mut entries.served_message, data));
    }
}

fn is_set(flag: Option<&Spelled<bool>>) -> bool {
    match flag {
        Some(Spelled::Value(on)) => *on,
        Some(Spelled::Text(text)) => lax_bool(&text.as_str().into()) == Some(true),
        None => false,
    }
}

/// The cost map row of the model `deployment` calls.
fn cost_map_model(deployment: &Deployment, catalog: &Catalog) -> Option<Model> {
    let params = &deployment.params;
    model_row(
        &params.model,
        params.custom_llm_provider.as_deref(),
        catalog,
    )
}

fn model_row(model: &str, provider: Option<&str>, catalog: &Catalog) -> Option<Model> {
    messages_model_info(catalog, model, provider).and_then(|row| Model::from_fields(&row).ok())
}

/// How the messages route shapes a call to `deployment`: the `configured` settings under its own
/// `drop_params` and `additional_drop_params`, the capabilities `catalog` and its `model_info`
/// declare, and for Claude on Vertex AI the model's `supported_regions`, which route the call as
/// they route it in Python.
fn shaping(
    deployment: &Deployment,
    catalog: &Catalog,
    configured: &MessagesSettings,
) -> MessagesShaping {
    let params = &deployment.params;
    let drop_params = configured.global_drop_params || is_set(params.drop_params.as_ref());
    let base_model = params.extra.get("base_model").and_then(Value::as_str);
    let cost_map_model = cost_map_model(deployment, catalog);
    MessagesShaping {
        settings: MessagesSettings {
            drop_params,
            drops_unsupported_params: drop_params,
            additional_drop_params: params
                .extra
                .get("additional_drop_params")
                .map(drop_paths)
                .unwrap_or_default(),
            base_model: base_model.map(str::to_owned),
            ..configured.clone()
        },
        capabilities: messages_route_capabilities(
            catalog,
            &params.model,
            params.custom_llm_provider.as_deref(),
            base_model,
            &|capability| {
                deployment
                    .model_info
                    .raw
                    .get(capability)
                    .and_then(Value::as_bool)
            },
        ),
        cache_policy: Policy::from(&params.cache_control_injection_points),
        cache_limits: cost_map_model
            .as_ref()
            .map_or_else(CacheLimits::default, CacheLimits::from),
        vertex: match deployment.provider() {
            VERTEX_AI => VertexShaping {
                supported_regions: supported_regions(catalog, &params.model),
            },
            _ => VertexShaping::default(),
        },
    }
}

fn project(
    deployment: &Deployment,
    deployment_shaping: MessagesShaping,
    default_caching: Option<&DefaultCaching>,
    body: Map<String, Value>,
    headers: &HeaderMap,
    max_base64_length: usize,
) -> Result<MessagesCall, Error> {
    let shaping =
        with_header_stream_cost(with_request_settings(deployment_shaping, &body), headers);
    let tools = merged_tools(deployment, body.get(TOOLS)).map(|tools| (TOOLS.to_owned(), tools));
    let params = &deployment.params;
    let client_params = body
        .into_iter()
        .filter(|(name, _)| {
            !REQUEST_SETTINGS.contains(&name.as_str())
                && !call_controls::BODY_KEYS.contains(&name.as_str())
                && !END_USER_KEYS.contains(&name.as_str())
        })
        .map(|(name, value)| match name.as_str() {
            "model" => (name, Value::from(params.model.as_str())),
            _ => (name, value),
        });
    let body = deployment_default_params(deployment)
        .chain(client_params)
        .chain(tools)
        .collect();
    let shaping = match default_caching.and_then(|defaults| defaults.for_request(&body, headers)) {
        Some(defaults) => MessagesShaping {
            cache_policy: defaults.clone(),
            ..shaping
        },
        None => shaping,
    };
    record::write(|entries| {
        entries.logged_request.record_attempt_body(
            &body,
            &shaping.settings.additional_drop_params,
            shaping.settings.reasoning_auto_summary,
            max_base64_length,
        );
    });
    Ok(MessagesCall {
        body: messages_body(body)?,
        api_key: routing::api_key(deployment),
        api_base: params.api_base.clone(),
        custom_llm_provider: params.custom_llm_provider.clone(),
        litellm_params: params.clone(),
        extra_headers: None,
        provider_specific_header: anthropic_api_headers(headers),
        timeout: None,
        shaping,
    })
}

/// The deployment's settings with the request's own laid over them, as Python lays a call's
/// kwargs over the deployment's (`{**deployment, **request}`). The request's `drop_params` turns
/// dropping on or off for its call, and `litellm_settings.drop_params` keeps it on whatever the
/// request says (`litellm.drop_params or drop_params`).
fn with_request_settings(shaping: MessagesShaping, body: &Map<String, Value>) -> MessagesShaping {
    let settings = shaping.settings;
    let drops = body
        .get("drop_params")
        .map(|requested| settings.global_drop_params || is_on(requested));
    let additional_drop_params = body.get("additional_drop_params").map(drop_paths);
    MessagesShaping {
        settings: MessagesSettings {
            drop_params: drops.unwrap_or(settings.drop_params),
            drops_unsupported_params: drops.unwrap_or(settings.drops_unsupported_params),
            additional_drop_params: additional_drop_params
                .unwrap_or(settings.additional_drop_params),
            ..settings
        },
        ..shaping
    }
}

/// `include_cost_in_streaming_usage` turned on for the call by its own header, as Python's
/// `stream_cost_injection_requested` reads it, except that the header is read by the one flag rule
/// where Python takes only `true`.
fn with_header_stream_cost(shaping: MessagesShaping, headers: &HeaderMap) -> MessagesShaping {
    let requested = headers
        .get(INCLUDE_COST_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| lax_bool(&text.into()))
        == Some(true);
    let settings = shaping.settings;
    MessagesShaping {
        settings: MessagesSettings {
            whole_sse_frames: settings.whole_sse_frames || requested,
            inject_stream_cost: settings.inject_stream_cost || requested,
            ..settings
        },
        ..shaping
    }
}

/// `lax_bool(value) is True`, the rule Python reads a call's `drop_params` by.
fn is_on(value: &Value) -> bool {
    lax_bool(&from_json(value.clone())) == Some(true)
}

/// `additional_drop_paths`: the text entries of a list, and none for any other value.
fn drop_paths(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|paths| {
            paths
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// `clamp_max_tokens`: `body` asking for no more output than the cost map says the deployment's
/// model can answer with. The row is found as `get_max_tokens` finds it, under the model as
/// written and then without its provider. A model newer than the cost map has the row its name
/// resolves to, which the Python router registers for it, and one with no limit keeps what was
/// asked. `get_modified_max_tokens` also leaves room for the prompt where input and output share
/// one window, which no Claude row does.
fn with_clamped_max_tokens(
    mut body: Map<String, Value>,
    deployment: &Deployment,
    catalog: &Catalog,
) -> Map<String, Value> {
    const MAX_TOKENS: &str = "max_tokens";
    const MAX_OUTPUT_TOKENS: &str = "max_output_tokens";
    let written = deployment.params.model.as_str();
    let rows = [written, deployment.served_model().model].map(|name| catalog.get(name));
    let limit = if rows.iter().any(Option::is_some) {
        rows.into_iter()
            .flatten()
            .find_map(|row| row.get(MAX_OUTPUT_TOKENS)?.as_u64())
    } else {
        messages_model_info(
            catalog,
            written,
            deployment.params.custom_llm_provider.as_deref(),
        )
        .and_then(|row| row.get(MAX_OUTPUT_TOKENS)?.as_u64())
    };
    let asked = body.get(MAX_TOKENS).and_then(Value::as_f64);
    if let (Some(limit), Some(asked)) = (limit, asked)
        && asked > limit as f64
    {
        body.insert(MAX_TOKENS.to_owned(), limit.into());
    }
    body
}

fn deployment_default_params(
    deployment: &Deployment,
) -> impl Iterator<Item = (String, Value)> + '_ {
    MessagesOptionalParams::fields()
        .filter(|name| *name != TOOLS)
        .filter_map(|name| {
            let value = deployment.params.extra.get(name)?;
            Some((name.to_owned(), value.clone()))
        })
}

fn merged_tools(deployment: &Deployment, client_tools: Option<&Value>) -> Option<Value> {
    let deployment_tools = deployment.params.extra.get(TOOLS)?.as_array()?;
    let client_tools: &[Value] = match client_tools.unwrap_or(&Value::Null) {
        Value::Null => &[],
        Value::Array(tools) => tools,
        _ => return None,
    };
    Some(
        deployment_tools
            .iter()
            .chain(client_tools)
            .cloned()
            .collect(),
    )
}

fn anthropic_api_headers(headers: &HeaderMap) -> Option<ProviderSpecificHeaders> {
    let scopes = [
        (
            ANTHROPIC_API_HEADER_PROVIDERS,
            ANTHROPIC_API_HEADERS.as_slice(),
        ),
        ("openrouter", OPENROUTER_API_HEADERS.as_slice()),
    ];
    let forwarded: Vec<ProviderSpecificHeader> = scopes
        .into_iter()
        .filter_map(|(provider, names)| {
            let extra_headers: Map<String, Value> = names
                .iter()
                .filter_map(|name| {
                    let value = headers.get(*name)?.to_str().ok()?;
                    Some(((*name).to_owned(), Value::from(value)))
                })
                .collect();
            (!extra_headers.is_empty()).then(|| ProviderSpecificHeader {
                custom_llm_provider: provider.into(),
                extra_headers,
            })
        })
        .collect();
    (!forwarded.is_empty()).then_some(ProviderSpecificHeaders::Many(forwarded))
}

/// What a complete answer's `usage` counts. A stream's is read from its events.
fn counts(ran: &Streamed<Messages>) -> Option<Counts> {
    let usage = match ran {
        RouteOutput::Complete(MessagesBody::Message(message)) => message.usage.as_ref(),
        RouteOutput::Complete(MessagesBody::Unchecked(fields)) => fields.get("usage"),
        RouteOutput::Stream { .. } => None,
    }?;
    MessagesStreamUsage::deserialize(usage)
        .ok()
        .map(Counts::from)
}

/// An Anthropic Messages event. `message_start` counts the input and `message_delta` the output,
/// only a `content_block_delta` carries generated output (`is_anthropic_content_delta_chunk`),
/// and an `error` event is answered as its error type is before a stream, with the event's own
/// data as the body (`parse_anthropic_error_event`).
pub(crate) fn read_event(data: &str) -> Reading {
    if MessagesStreamEvent::is_content_block_delta(data) {
        return Reading::of(Kind::Content);
    }
    match serde_json::from_str(data) {
        Ok(MessagesStreamEvent::MessageStart { message }) => Reading::lifecycle(message.usage),
        Ok(
            MessagesStreamEvent::MessageDelta { usage, .. }
            | MessagesStreamEvent::MessageStop { usage, .. },
        ) => Reading::lifecycle(usage),
        Ok(MessagesStreamEvent::ContentBlockDelta { .. }) => Reading::of(Kind::Content),
        Ok(MessagesStreamEvent::Error { error }) => Reading::of(Kind::Failed {
            status: error.error_type.status(),
            data: data.to_owned(),
        }),
        Ok(
            MessagesStreamEvent::ContentBlockStart { .. }
            | MessagesStreamEvent::ContentBlockStop { .. }
            | MessagesStreamEvent::Ping
            | MessagesStreamEvent::Other(_),
        )
        | Err(_) => Reading::of(Kind::Lifecycle),
    }
}

impl From<MessagesStreamUsage> for Counts {
    fn from(usage: MessagesStreamUsage) -> Self {
        Self {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cache_creation_input_tokens: usage.cache_creation_input_tokens,
            cache_read_input_tokens: usage.cache_read_input_tokens,
        }
    }
}

#[cfg(test)]
mod tests {
    use litellm_llms::prompt_cache::Sections;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::test_support::deployment;

    fn deployment_shaping(global: bool, drop_params: bool) -> MessagesShaping {
        MessagesShaping {
            settings: MessagesSettings {
                global_drop_params: global,
                drop_params,
                drops_unsupported_params: drop_params,
                additional_drop_params: vec!["deployment".to_owned()],
                ..MessagesSettings::default()
            },
            ..MessagesShaping::default()
        }
    }

    #[rstest]
    #[case::the_deployments_when_the_request_names_none(json!({}), false, true, true)]
    #[case::a_request_turning_it_on(json!({"drop_params": true}), false, false, true)]
    #[case::a_flag_word(json!({"drop_params": " yes "}), false, false, true)]
    #[case::a_number_that_is_no_flag(json!({"drop_params": 2}), false, true, false)]
    #[case::a_request_turning_it_off(json!({"drop_params": false}), false, true, false)]
    #[case::null_turning_it_off(json!({"drop_params": null}), false, true, false)]
    #[case::the_config_over_a_request_turning_it_off(
        json!({"drop_params": false}),
        true,
        true,
        true
    )]
    fn a_requests_drop_params_lays_over_the_deployments(
        #[case] body: Value,
        #[case] global: bool,
        #[case] deployment: bool,
        #[case] expected: bool,
    ) {
        let settings = with_request_settings(
            deployment_shaping(global, deployment),
            body.as_object().unwrap(),
        )
        .settings;

        assert_eq!(
            (settings.drop_params, settings.drops_unsupported_params),
            (expected, expected)
        );
    }

    #[rstest]
    #[case::the_deployments_when_the_request_names_none(json!({}), &["deployment"])]
    #[case::the_requests_in_its_place(
        json!({"additional_drop_params": ["request", 1, "nested.path"]}),
        &["request", "nested.path"]
    )]
    #[case::none_for_null(json!({"additional_drop_params": null}), &[])]
    #[case::none_for_text(json!({"additional_drop_params": "request"}), &[])]
    fn a_requests_additional_drop_params_replace_the_deployments(
        #[case] body: Value,
        #[case] expected: &[&str],
    ) {
        let settings =
            with_request_settings(deployment_shaping(false, false), body.as_object().unwrap())
                .settings;

        assert_eq!(settings.additional_drop_params, expected);
    }

    const CACHED_USAGE: &str = r#""usage":{"input_tokens":7,"output_tokens":5,"cache_creation_input_tokens":100,"cache_read_input_tokens":20}"#;

    #[rstest]
    #[case::a_message(
        r#"{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":"end_turn","stop_sequence":null,USAGE}"#
    )]
    #[case::a_body_that_is_not_a_message(r#"{"type":"message",USAGE}"#)]
    fn a_complete_answer_counts_the_cache_it_wrote_and_read(#[case] body: &str) {
        let body: MessagesBody =
            serde_json::from_str(&body.replace("USAGE", CACHED_USAGE)).unwrap();
        assert_eq!(
            counts(&RouteOutput::Complete(body)).map(Counts::total),
            Some(132)
        );
    }

    fn catalog() -> Catalog {
        Catalog::parse(br#"{"provider-model": {"litellm_provider": "provider"}}"#)
            .unwrap()
            .value
    }

    #[rstest]
    #[case::over_the_limit("anthropic/claude-small", json!(9000), json!(4096))]
    #[case::at_the_limit("anthropic/claude-small", json!(4096), json!(4096))]
    #[case::under_the_limit("anthropic/claude-small", json!(16), json!(16))]
    #[case::a_float_over_the_limit("anthropic/claude-small", json!(4096.5), json!(4096))]
    #[case::the_row_of_the_model_as_written("bedrock/claude-small", json!(9000), json!(512))]
    #[case::a_row_without_a_limit("anthropic/claude-open", json!(9000), json!(9000))]
    #[case::no_row("anthropic/claude-new", json!(9000), json!(9000))]
    #[case::a_model_newer_than_the_cost_map("anthropic/claude-next-9", json!(9000), json!(2048))]
    #[case::text("anthropic/claude-small", json!("9000"), json!("9000"))]
    fn max_tokens_is_lowered_to_what_the_model_can_answer_with(
        #[case] model: &str,
        #[case] asked: Value,
        #[case] expected: Value,
    ) {
        let catalog = Catalog::parse(
            json!({
                "claude-small": {"litellm_provider": "anthropic", "max_output_tokens": 4096},
                "bedrock/claude-small": {"litellm_provider": "bedrock", "max_output_tokens": 512},
                "claude-open": {"litellm_provider": "anthropic"},
                "fallback_generalizations": {"rules": [{
                    "name": "next", "pattern": "claude-next-", "description": "a new family",
                    "model_info": {"mode": "chat", "max_output_tokens": 2048},
                }]},
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap()
        .value;
        let body = Map::from_iter([("max_tokens".to_owned(), asked)]);

        let clamped = with_clamped_max_tokens(
            body,
            &deployment(json!({"model": model}), json!({})),
            &catalog,
        );

        assert_eq!(clamped["max_tokens"], expected);
    }

    #[rstest]
    #[case::unset(false, json!({}), false)]
    #[case::deployment_flag(false, json!({"drop_params": true}), true)]
    #[case::deployment_word(false, json!({"drop_params": " True "}), true)]
    #[case::deployment_off(false, json!({"drop_params": false}), false)]
    #[case::deployment_unknown_word(false, json!({"drop_params": "maybe"}), false)]
    #[case::deployment_yes(false, json!({"drop_params": "yes"}), true)]
    #[case::deployment_no(false, json!({"drop_params": "no"}), false)]
    #[case::global(true, json!({}), true)]
    #[case::global_over_deployment_off(true, json!({"drop_params": false}), true)]
    fn configured_drop_params_reach_the_deployment(
        #[case] drops_params_globally: bool,
        #[case] litellm_params: Value,
        #[case] expected: bool,
    ) {
        let params = json!({"model": "provider/model"})
            .as_object()
            .cloned()
            .into_iter()
            .flatten()
            .chain(litellm_params.as_object().cloned().unwrap())
            .collect();
        let deployment = deployment(Value::Object(params), json!({}));

        let configured = MessagesSettings {
            global_drop_params: drops_params_globally,
            ..MessagesSettings::default()
        };

        let settings = shaping(&deployment, &catalog(), &configured).settings;

        assert_eq!(
            (settings.drop_params, settings.drops_unsupported_params),
            (expected, expected)
        );
    }

    #[rstest]
    #[case::declared(json!({"supports_reasoning": true}), true)]
    #[case::declared_off(json!({"supports_reasoning": false}), false)]
    #[case::undeclared(json!({}), false)]
    fn model_info_flags_reach_the_deployment(#[case] model_info: Value, #[case] expected: bool) {
        let deployment = deployment(json!({"model": "anthropic/claude-unlisted-9"}), model_info);

        let capabilities =
            shaping(&deployment, &catalog(), &MessagesSettings::default()).capabilities;

        assert_eq!(capabilities.supports_reasoning, expected);
    }

    #[test]
    fn the_cost_map_row_states_how_many_cache_breakpoints_a_call_takes() {
        let catalog = Catalog::parse(
            br#"{"anthropic/claude-capped": {"litellm_provider": "anthropic", "prompt_cache_max_breakpoints": 2, "supports_bedrock_tool_cache_point": false}}"#,
        )
        .unwrap()
        .value;
        let deployment = deployment(json!({"model": "anthropic/claude-capped"}), json!({}));

        assert_eq!(
            shaping(&deployment, &catalog, &MessagesSettings::default()).cache_limits,
            CacheLimits {
                most_marks: 2,
                sections: Sections {
                    tools: false,
                    ..Sections::ALL
                },
                ..CacheLimits::default()
            }
        );
    }

    #[test]
    fn configured_settings_reach_the_deployment() {
        let deployment = deployment(
            json!({"model": "provider/model", "drop_params": false}),
            json!({}),
        );
        let configured = MessagesSettings {
            global_drop_params: true,
            reasoning_auto_summary: true,
            request_timeout: Some(30.0),
            ..MessagesSettings::default()
        };

        let settings = shaping(&deployment, &catalog(), &configured).settings;

        assert_eq!(
            (
                settings.global_drop_params,
                settings.reasoning_auto_summary,
                settings.request_timeout
            ),
            (true, true, Some(30.0))
        );
    }

    #[rstest]
    #[case::a_list(json!(["metadata.user_id", 1, "thinking"]), &["metadata.user_id", "thinking"])]
    #[case::text(json!("metadata.user_id"), &[])]
    #[case::a_map(json!({"metadata": "user_id"}), &[])]
    fn a_deployments_additional_drop_params_are_the_text_entries_of_its_list(
        #[case] written: Value,
        #[case] expected: &[&str],
    ) {
        let deployment = deployment(
            json!({"model": "provider/model", "additional_drop_params": written}),
            json!({}),
        );

        let settings = shaping(&deployment, &catalog(), &MessagesSettings::default()).settings;

        assert_eq!(settings.additional_drop_params, expected);
    }

    #[rstest]
    #[case::message_start(
        r#"{"type":"message_start","index":0,"message":{"id":"msg_1","model":"provider-model","role":"assistant"}}"#,
        Some(Some(
            r#"{"type":"message_start","index":0,"message":{"id":"msg_1","model":"public","role":"assistant"}}"#
        ))
    )]
    #[case::message_start_naming_no_model(
        r#"{"type":"message_start","message":{"id":"msg_1"}}"#,
        Some(Some(r#"{"type":"message_start","message":{"id":"msg_1","model":"public"}}"#))
    )]
    #[case::message_start_already_naming_it(
        r#"{"type":"message_start","message":{"model":"public"}}"#,
        Some(None)
    )]
    #[case::message_start_without_a_message(r#"{"type":"message_start"}"#, Some(None))]
    #[case::another_event(
        r#"{"type":"content_block_delta","delta":{"text":"message_start"}}"#,
        Some(None)
    )]
    #[case::not_json("[DONE]", Some(None))]
    #[case::a_ping(r#"{"type":"ping"}"#, None)]
    fn the_message_start_event_names_a_streams_model_and_nothing_else_changes(
        #[case] event: &str,
        #[case] expected: Option<Option<&str>>,
    ) {
        let read = match message_start(event, "public") {
            Stamp::Later => None,
            Stamp::Never => Some(None),
            Stamp::Now(data) => Some(Some(data)),
        };

        assert_eq!(read.as_ref().map(|named| named.as_deref()), expected);
    }

    /// A provider's stream goes out as it was sent, so the reader takes events Anthropic itself
    /// would never send: a strict reading would hold back content or lose the usage they carry.
    #[rstest]
    #[case::a_start_counts_its_input(
        r#"{"type":"message_start","message":{"usage":{"input_tokens":7}}}"#,
        Kind::Lifecycle,
        Some(7)
    )]
    #[case::a_start_counts_the_cache_it_wrote_and_read(
        r#"{"type":"message_start","message":{"usage":{"input_tokens":7,"cache_creation_input_tokens":100,"cache_read_input_tokens":20}}}"#,
        Kind::Lifecycle,
        Some(127)
    )]
    #[case::a_closing_delta_counts_its_output(
        r#"{"type":"message_delta","delta":{},"usage":{"output_tokens":5}}"#,
        Kind::Lifecycle,
        Some(5)
    )]
    #[case::a_ping_says_nothing(r#"{"type":"ping"}"#, Kind::Lifecycle, None)]
    #[case::a_block_opening_is_not_content_yet(
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
        Kind::Lifecycle,
        None
    )]
    #[case::a_text_delta_is_content(
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
        Kind::Content,
        None
    )]
    #[case::a_delta_of_a_type_not_named_yet_is_content(
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"future_delta","payload":1}}"#,
        Kind::Content,
        None
    )]
    #[case::a_known_delta_with_a_field_of_another_shape_is_content(
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":["hi"]}}"#,
        Kind::Content,
        None
    )]
    #[case::a_delta_without_an_index_is_no_content(
        r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}"#,
        Kind::Lifecycle,
        None
    )]
    #[case::a_delta_with_a_text_index_is_no_content(
        r#"{"type":"content_block_delta","index":"0","delta":{"type":"text_delta","text":"hi"}}"#,
        Kind::Lifecycle,
        None
    )]
    #[case::a_delta_without_its_delta_is_no_content(
        r#"{"type":"content_block_delta","index":0}"#,
        Kind::Lifecycle,
        None
    )]
    #[case::a_null_delta_is_content(
        r#"{"type":"content_block_delta","index":0,"delta":null}"#,
        Kind::Content,
        None
    )]
    #[case::a_delta_with_escapes_in_its_type_is_content(
        r#"{"type":"content_block\u005fdelta","index":0,"delta":{}}"#,
        Kind::Content,
        None
    )]
    #[case::an_error_without_a_type_is_no_failure(r#"{"type":"error"}"#, Kind::Lifecycle, None)]
    #[case::data_that_is_no_event_says_nothing("[DONE]", Kind::Lifecycle, None)]
    fn a_messages_event_that_is_no_error_says_whether_content_began_and_what_it_counts(
        #[case] data: &str,
        #[case] kind: Kind,
        #[case] total_tokens: Option<u64>,
    ) {
        let reading = read_event(data);

        assert_eq!(
            (reading.kind, reading.usage.map(Counts::total)),
            (kind, total_tokens)
        );
    }

    #[rstest]
    #[case::overloaded(
        r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#,
        529
    )]
    #[case::without_a_message(r#"{"type":"error","error":{"type":"overloaded_error"}}"#, 529)]
    #[case::refused(
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"no"}}"#,
        400
    )]
    #[case::of_a_type_not_named_yet(
        r#"{"type":"error","error":{"type":"future_error","message":"busy"}}"#,
        500
    )]
    fn a_messages_error_event_is_answered_as_its_type_is_before_a_stream_with_its_own_data(
        #[case] data: &str,
        #[case] status: u16,
    ) {
        assert_eq!(
            read_event(data),
            Reading::of(Kind::Failed {
                status,
                data: data.to_owned()
            })
        );
    }
}
