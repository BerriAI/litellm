use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use litellm_http::{HttpSettings, Resolution};
use litellm_inference_messages::{
    Error, MessagesBody, MessagesCall, MessagesSettings, MessagesShaping,
    route::{Messages, MessagesMachine, MessagesOutput},
};
use litellm_inference_testing::RecordingSecrets;
use litellm_llms_types::formats::messages::{MessagesRequest, MessagesResponse};
use litellm_secrets::source::SecretSource;
use rstest::fixture;
use serde_json::{Map, Value, json};
use wiremock::ResponseTemplate;

#[path = "../support/mod.rs"]
mod support;
use support::*;

mod conformance;
mod gateway;
mod host;
mod pre_request;
mod pricing;
mod request;
mod response;
mod retry;
mod secrets;
mod stream;
mod tencent;
mod transport;

const MODEL: &str = "claude-sonnet-4-5";

fn object(value: Value) -> Map<String, Value> {
    let Value::Object(map) = value else {
        panic!("expected a json object, got {value}");
    };
    map
}

fn body(value: Value) -> MessagesRequest {
    serde_json::from_value(value).unwrap()
}

fn with_fields(call: MessagesCall, fields: Value) -> MessagesCall {
    let current = object(serde_json::to_value(&call.body).unwrap());
    MessagesCall {
        body: body(Value::Object(
            current.into_iter().chain(object(fields)).collect(),
        )),
        ..call
    }
}

fn with_model(call: MessagesCall, model: &str) -> MessagesCall {
    with_fields(call, json!({"model": model}))
}

fn message_body() -> Value {
    json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "hi"}],
        "model": MODEL,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 2}
    })
}

fn message_response() -> ResponseTemplate {
    json_response(message_body())
}

/// A non-streaming call with nothing that would authenticate or route it, so each test
/// states the provider, credentials, and base it depends on.
#[fixture]
fn call() -> MessagesCall {
    MessagesCall {
        body: body(json!({
            "model": MODEL,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        })),
        api_key: None,
        api_base: None,
        custom_llm_provider: Some("anthropic".into()),
        litellm_params: Default::default(),
        extra_headers: None,
        provider_specific_header: None,
        timeout: Some(Duration::from_secs(5)),
        shaping: MessagesShaping::default(),
    }
}

fn headers<'a>(pairs: impl IntoIterator<Item = (&'a str, &'a str)>) -> Option<Map<String, Value>> {
    Some(
        pairs
            .into_iter()
            .map(|(name, value)| (name.to_string(), Value::from(value)))
            .collect(),
    )
}

fn machine(secrets: Arc<dyn SecretSource>) -> impl FnOnce(MessagesCall) -> MessagesMachine {
    move |request| messages_route(secrets).machine(request, None)
}

async fn run_with(
    secrets: Arc<RecordingSecrets>,
    call: MessagesCall,
) -> Result<MessagesOutput, Error> {
    let host = LocalMessagesHost::new(call);
    litellm_host_native::in_process::run_hosted(machine(secrets)(host.request()?), host.runtime())
        .await
}

/// The Python host's `get_azure_ad_token`, which these tests never reach without failing on it.
#[derive(Debug)]
struct UnreachablePythonHost;

impl litellm_auth::TokenProvider for UnreachablePythonHost {
    fn acquire(&self) -> litellm_auth::TokenFuture<'_> {
        Box::pin(async {
            Err(litellm_auth::Error::CredentialAcquisition(
                litellm_auth::ErrorDetail::Unresolved {
                    subject: "the test's Python host",
                },
            ))
        })
    }
}

/// Runs the route as python-bridge wires it, with a Python host for Entra ID flows.
async fn run_hosted_with(
    secrets: Arc<RecordingSecrets>,
    call: MessagesCall,
) -> Result<MessagesOutput, Error> {
    let host = LocalMessagesHost::new(call);
    let route = messages_route(secrets).with_azure_ad_token_hosts(
        litellm_llms::base_llm::auth::AzureAdTokenHosts {
            caller: None,
            host: Some(litellm_auth::TokenProviderHandle::new(Arc::new(
                UnreachablePythonHost,
            ))),
        },
    );
    litellm_host_native::in_process::run_hosted(
        route.machine(host.request()?, None),
        host.runtime(),
    )
    .await
}

/// Runs the route with a secret source that knows nothing, so no environment leaks in.
async fn run(call: MessagesCall) -> Result<MessagesOutput, Error> {
    run_with(Arc::new(RecordingSecrets::empty()), call).await
}

async fn run_message(call: MessagesCall) -> MessagesResponse {
    match run(call).await.expect("messages call succeeds") {
        MessagesOutput::Complete(message) => match message {
            MessagesBody::Message(message) => *message,
            MessagesBody::Unchecked(_) => panic!("a call returned no message"),
        },
        MessagesOutput::StreamEnded | MessagesOutput::Detached | MessagesOutput::HandedOver => {
            panic!("a non-streaming call returned a stream")
        }
    }
}

struct LocalMessagesHost {
    call: Mutex<Option<MessagesCall>>,
}

impl LocalMessagesHost {
    fn new(call: MessagesCall) -> Self {
        Self {
            call: Mutex::new(Some(call)),
        }
    }
}

impl LocalMessagesHost {
    pub fn request(&self) -> Result<MessagesCall, Error> {
        self.call
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
            .ok_or(litellm_llms::Error::MissingField("messages request").into())
    }
    pub fn runtime(&self) -> litellm_host_native::in_process::Host<'_, (), Self, ()> {
        litellm_host_native::in_process::Host {
            services: &(),
            interceptors: self,
            stream: &(),
            observers: None,
        }
    }
}

impl litellm_host::lifecycle::CallObserver for LocalMessagesHost {
    fn observe(&self, _: litellm_host::lifecycle::CallEvent) {}
}
impl litellm_host::interceptors::Interceptors<<Messages as litellm_host::protocol::Protocol>::Error>
    for LocalMessagesHost
{
    async fn before_provider_request(
        &self,
        wire: litellm_host::interceptors::WireRequest,
        _: litellm_host::interceptors::RequestContext,
    ) -> Result<
        litellm_host::interceptors::WireRequest,
        <Messages as litellm_host::protocol::Protocol>::Error,
    > {
        Ok(wire)
    }
    async fn after_provider_response(
        &self,
        raw: litellm_host::interceptors::RawResponse,
    ) -> Result<(), <Messages as litellm_host::protocol::Protocol>::Error> {
        litellm_host::lifecycle::CallObserver::observe(
            self,
            litellm_host::lifecycle::CallEvent::Execution(
                litellm_host::lifecycle::ExecutionEvent::ProviderResponseReceived { raw },
            ),
        );
        Ok(())
    }
}
