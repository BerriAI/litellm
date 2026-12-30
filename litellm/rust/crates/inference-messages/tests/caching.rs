mod support;

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use litellm_cache_memory::InMemoryCache;
use litellm_cache_response::{
    CacheOptions, CacheScope, ResponseCache, ResponseCacheConfig, ResponseCacheService, ScopedCache,
};
use litellm_host::interceptors::{
    Cost, ExecutionFacts, Interceptors, ProviderIdentity, RawResponse, RequestContext,
    ResultSource, WireRequest,
};
use litellm_inference::{
    Error,
    caching::{CacheRequest, execute_unary},
};
use rstest::{fixture, rstest};
use serde_json::{Value, json};

#[fixture]
fn cache() -> Arc<dyn ResponseCacheService> {
    Arc::new(
        ResponseCache::new(Arc::new(InMemoryCache::new(
            Some(100),
            Some(Duration::from_secs(60)),
        )))
        .with_config(ResponseCacheConfig {
            namespace: "test".into(),
            max_entry_bytes: 4096,
        }),
    )
}

#[rstest]
#[case::system("system", json!("answer ALPHA"), json!("answer BETA"))]
#[case::stop_sequences("stop_sequences", json!(["STOP"]), json!(["END"]))]
#[case::top_k("top_k", json!(5), json!(10))]
#[case::tools("tools", json!([{"name":"a","input_schema":{"type":"object"}}]), json!([{"name":"b","input_schema":{"type":"object"}}]))]
#[case::tool_choice("tool_choice", json!({"type":"auto"}), json!({"type":"none"}))]
#[tokio::test]
async fn messages_cache_identity_includes_provider_native_parameters(
    cache: Arc<dyn ResponseCacheService>,
    #[case] field: &str,
    #[case] original: Value,
    #[case] changed: Value,
) {
    use litellm_inference_messages::{MessagesBody, route::Messages};
    use litellm_llms_types::formats::messages::MessagesResponse;

    let calls = AtomicUsize::new(0);
    for (value, expected_call) in [(original.clone(), 0), (changed, 1), (original, 0)] {
        let response = execute_unary::<Messages, _, _>(
            CacheRequest::from_wire(
                ProviderIdentity {
                    model: "test".into(),
                    provider: "anthropic".into(),
                },
                Some(&WireRequest {
                    url: "https://example.test/v1/messages".into(),
                    headers: vec![],
                    body: json!({
                        "model":"test", "messages":[{"role":"user","content":"hello"}],
                        "max_tokens":32, (field):value
                    }),
                }),
            ),
            Some(cache.clone()),
            Some(CacheOptions::new(CacheScope::Shared)),
            &(),
            None,
            || async {
                let call = calls.fetch_add(1, Ordering::SeqCst);
                Ok(MessagesBody::Message(Box::new(
                    serde_json::from_value::<MessagesResponse>(json!({
                        "id":call.to_string(), "type":"message", "role":"assistant", "model":"test",
                        "content":[{"type":"text","text":format!("answer {call}")}],
                        "stop_reason":"end_turn", "stop_sequence":null
                    }))
                    .unwrap(),
                )))
            },
        )
        .await
        .unwrap();
        let MessagesBody::Message(response) = response else {
            panic!("expected a message");
        };
        assert_eq!(response.id, expected_call.to_string());
        assert_eq!(
            response.content[0]["text"],
            format!("answer {expected_call}")
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

struct ChangingSecrets {
    revision: AtomicUsize,
    endpoints: [String; 2],
    change_credentials: bool,
}

impl litellm_secrets::source::SecretSource for ChangingSecrets {
    fn get_secret_str<'a>(
        &'a self,
        name: &'a str,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<Option<litellm_secret_value::SecretValue>, litellm_secrets::Error>,
    > {
        Box::pin(async move {
            let revision = self.revision.load(Ordering::SeqCst);
            let value = if name.ends_with("_API_KEY") {
                Some(format!(
                    "key-{}",
                    if self.change_credentials { revision } else { 0 }
                ))
            } else if name.ends_with("_API_BASE") {
                Some(self.endpoints[revision].clone())
            } else {
                None
            };
            Ok(value.map(litellm_secret_value::SecretValue::new))
        })
    }
}

#[derive(Default)]
struct ChangingHooks {
    calls: AtomicUsize,
    rewrite: bool,
    facts: std::sync::Mutex<Vec<ExecutionFacts>>,
}

impl Interceptors<Error> for ChangingHooks {
    async fn before_provider_request(
        &self,
        mut wire: WireRequest,
        _: RequestContext,
    ) -> Result<WireRequest, Error> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if self.rewrite {
            wire.body["temperature"] = json!(if call < 2 { 0.1 } else { 0.8 });
        }
        Ok(wire)
    }

    async fn after_provider_response(&self, _: RawResponse) -> Result<(), Error> {
        Ok(())
    }

    async fn result_ready(&self, facts: ExecutionFacts) -> Result<(), Error> {
        self.facts.lock().unwrap().push(facts);
        Ok(())
    }
}

#[rstest]
#[case::credentials("credentials")]
#[case::endpoint("endpoint")]
#[case::callback("callback")]
#[tokio::test]
async fn messages_cache_identity_follows_resolved_configuration_and_request_callbacks(
    cache: Arc<dyn ResponseCacheService>,
    #[case] change: &str,
) {
    use litellm_inference_messages::MessagesCall;
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

    let first = MockServer::start().await;
    let second = MockServer::start().await;
    let response = json!({"id":"message-test", "type":"message", "role":"assistant", "model":"test",
        "content":[{"type":"text", "text":"answer"}], "stop_reason":"end_turn", "stop_sequence":null,
        "usage":{"input_tokens":3,"output_tokens":2}});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response.clone()))
        .expect(if change == "endpoint" { 1 } else { 2 })
        .mount(&first)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .expect(if change == "endpoint" { 1 } else { 0 })
        .mount(&second)
        .await;
    let secrets = Arc::new(ChangingSecrets {
        revision: AtomicUsize::new(0),
        endpoints: [
            first.uri(),
            if change == "endpoint" {
                second.uri()
            } else {
                first.uri()
            },
        ],
        change_credentials: change == "credentials",
    });
    let hooks = ChangingHooks {
        rewrite: change == "callback",
        ..Default::default()
    };
    for call in 0..4 {
        secrets
            .revision
            .store(usize::from(call >= 2), Ordering::SeqCst);
        let cache = ScopedCache::new(cache.clone(), CacheScope::Shared);
        support::messages_route(secrets.clone()).with_cache(cache).execute(MessagesCall {
            body: serde_json::from_value(json!({"model":"anthropic/cache-test-model","messages":[{"role":"user","content":"hello"}],"max_tokens":32})).unwrap(),
            api_key:None,api_base:None,custom_llm_provider:None,litellm_params:Default::default(),extra_headers:None,provider_specific_header:None,timeout:None,shaping:Default::default(),
        }, &hooks, None).await.unwrap();
    }
    assert_eq!(hooks.calls.load(Ordering::SeqCst), 4);
    {
        let facts = hooks.facts.lock().unwrap();
        assert_eq!(facts[0].source, ResultSource::Provider);
        assert_eq!(facts[2].source, ResultSource::Provider);
        let (
            ResultSource::Cache { key: first_key, .. },
            ResultSource::Cache {
                key: second_key, ..
            },
        ) = (&facts[1].source, &facts[3].source)
        else {
            panic!("unchanged effective requests must hit the cache");
        };
        assert_ne!(first_key, second_key);
    }
    let requests = first.received_requests().await.unwrap();
    if change == "credentials" {
        assert_ne!(
            requests[0].headers["x-api-key"],
            requests[1].headers["x-api-key"]
        );
    }
    if change == "callback" {
        assert_eq!(
            serde_json::from_slice::<Value>(&requests[0].body).unwrap()["temperature"],
            0.1
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&requests[1].body).unwrap()["temperature"],
            0.8
        );
    }
    first.verify().await;
    second.verify().await;
}

#[rstest]
#[case::reported(json!(0.37), Some(0.37))]
#[case::free(json!(0), Some(0.0))]
#[case::malformed(json!("invalid"), None)]
#[case::missing(Value::Null, None)]
#[tokio::test]
async fn provider_reported_cost_is_delivered_once_and_never_charged_for_a_cache_hit(
    cache: Arc<dyn ResponseCacheService>,
    #[case] cost: Value,
    #[case] expected: Option<f64>,
) {
    use litellm_inference_messages::{MessagesBody, MessagesCall, MessagesCallResponse};
    let response = json!({"id": "msg_cost", "type": "message", "role": "assistant", "model": "native-test",
        "content": [{"type": "text", "text": "answer"}], "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 2}, "cost": cost});
    let upstream = support::upstream([support::json_response(response)]).await;
    let hooks = ChangingHooks::default();
    let route = support::messages_route(litellm_inference_testing::no_secrets())
        .with_cache(ScopedCache::new(cache, CacheScope::Shared));
    let request = || {
        MessagesCall {
        body: serde_json::from_value(json!({"model": "native-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})).unwrap(),
        api_key: Some("eden-key".into()), api_base: Some(upstream.uri()), custom_llm_provider: Some("edenai".into()),
        litellm_params: Default::default(), extra_headers: None, provider_specific_header: None,
        timeout: None, shaping: Default::default(),
    }
    };
    let first = route.execute(request(), &hooks, None).await.unwrap();
    let second = route.execute(request(), &hooks, None).await.unwrap();
    let (MessagesCallResponse::Complete(first), MessagesCallResponse::Complete(second)) =
        (first, second)
    else {
        panic!("expected Messages responses");
    };
    assert_eq!(first, second);
    let MessagesBody::Message(first) = first else {
        panic!("expected a message");
    };
    assert_eq!(first.extra.get("cost"), Some(&cost));
    assert_eq!(support::received(&upstream).await.len(), 1);
    let facts = hooks.facts.lock().unwrap();
    let [provider, cached] = facts.as_slice() else {
        panic!("expected provider and cache results");
    };
    assert_eq!(provider.source, ResultSource::Provider);
    assert_eq!(
        provider.cost,
        expected.map_or(Cost::Deferred, |amount| Cost::Reported {
            amount: serde_json::Number::from_f64(amount).unwrap()
        })
    );
    assert!(matches!(cached.source, ResultSource::Cache { .. }));
    assert_eq!(cached.cost, Cost::CacheHit);
}

#[derive(Default)]
struct CallerKeyed {
    config: ResponseCacheConfig,
    entry: std::sync::Mutex<Option<Value>>,
}

impl ResponseCacheService for CallerKeyed {
    fn config(&self) -> &ResponseCacheConfig {
        &self.config
    }

    fn keyed_by_caller(&self) -> bool {
        true
    }

    fn lookup<'a>(
        &'a self,
        _: &'a litellm_cache_response::ResponseCacheRequest,
        _: Duration,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = Result<
                        Option<litellm_cache_response::CachedResponse>,
                        litellm_cache::Error,
                    >,
                > + Send
                + 'a,
        >,
    > {
        Box::pin(async move {
            let entry = self.entry.lock().unwrap().clone();
            Ok(
                entry.map(|response| litellm_cache_response::CachedResponse {
                    response,
                    age: None,
                }),
            )
        })
    }

    fn store<'a>(
        &'a self,
        _: &'a litellm_cache_response::ResponseCacheRequest,
        value: Value,
        _: Duration,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<(), litellm_cache::Error>> + Send + 'a>,
    > {
        Box::pin(async move {
            *self.entry.lock().unwrap() = Some(value);
            Ok(())
        })
    }
}

#[tokio::test]
async fn a_caller_keyed_hit_is_served_before_the_request_is_built_or_intercepted() {
    use litellm_inference_messages::{MessagesCall, MessagesCallResponse};

    let response = json!({"id": "msg_caller", "type": "message", "role": "assistant", "model": "native-test",
        "content": [{"type": "text", "text": "answer"}], "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 2}});
    let upstream = support::upstream([support::json_response(response)]).await;
    let hooks = ChangingHooks::default();
    let route = support::messages_route(litellm_inference_testing::no_secrets()).with_cache(
        ScopedCache::new(Arc::new(CallerKeyed::default()), CacheScope::Shared),
    );
    let request = |api_key: Option<&str>| {
        MessagesCall {
        body: serde_json::from_value(json!({"model": "native-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})).unwrap(),
        api_key: api_key.map(Into::into), api_base: Some(upstream.uri()), custom_llm_provider: Some("anthropic".into()),
        litellm_params: Default::default(), extra_headers: None, provider_specific_header: None,
        timeout: None, shaping: Default::default(),
    }
    };
    let first = route
        .execute(request(Some("key")), &hooks, None)
        .await
        .unwrap();
    let second = route.execute(request(None), &hooks, None).await.unwrap();
    let (MessagesCallResponse::Complete(first), MessagesCallResponse::Complete(second)) =
        (first, second)
    else {
        panic!("expected Messages responses");
    };
    assert_eq!(first, second);
    assert_eq!(support::received(&upstream).await.len(), 1);
    assert_eq!(hooks.calls.load(Ordering::SeqCst), 1);
    let facts = hooks.facts.lock().unwrap();
    let [provider, cached] = facts.as_slice() else {
        panic!("expected provider and cache results");
    };
    assert_eq!(provider.source, ResultSource::Provider);
    assert!(matches!(cached.source, ResultSource::Cache { .. }));
    assert_eq!(cached.cost, Cost::CacheHit);
}

#[rstest]
#[case::unary(false, true)]
#[case::streamed(true, false)]
#[tokio::test]
async fn a_mock_is_stored_under_the_caller_key_only_when_unstreamed(
    #[case] stream: bool,
    #[case] stored: bool,
) {
    use litellm_inference_messages::{
        MessagesBody, MessagesCall, MessagesCallResponse, MessagesSettings, MessagesShaping,
    };

    let mock = json!({"id": "msg_mock", "type": "message", "role": "assistant", "model": "native-test",
        "content": [{"type": "text", "text": "mocked"}], "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 2}});
    let upstream = support::upstream([]).await;
    let hooks = ChangingHooks::default();
    let service = Arc::new(CallerKeyed::default());
    let route = support::messages_route(litellm_inference_testing::no_secrets())
        .with_cache(ScopedCache::new(service.clone(), CacheScope::Shared));
    let call = MessagesCall {
        body: serde_json::from_value(json!({"model": "native-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": stream})).unwrap(),
        api_key: Some("key".into()), api_base: Some(upstream.uri()), custom_llm_provider: Some("anthropic".into()),
        litellm_params: Default::default(), extra_headers: None, provider_specific_header: None,
        timeout: None,
        shaping: MessagesShaping {
            settings: MessagesSettings {
                mock_response: serde_json::from_value(mock.clone()).unwrap(),
                ..Default::default()
            },
            ..Default::default()
        },
    };

    let output = route.execute(call, &hooks, None).await.unwrap();

    let MessagesCallResponse::Complete(MessagesBody::Unchecked(body)) = output else {
        panic!("expected the mock as a whole response");
    };
    assert_eq!(Value::Object(body), mock);
    assert!(support::received(&upstream).await.is_empty());
    assert_eq!(hooks.calls.load(Ordering::SeqCst), 0);
    assert!(hooks.facts.lock().unwrap().is_empty());
    assert_eq!(service.entry.lock().unwrap().is_some(), stored);
}

const STREAMED: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-haiku-5-5\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"answer\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

/// Only a stream read to its end fills the cache, so a stream its client drops, after all of its
/// events arrived but before its end, leaves the next identical call to the provider.
#[rstest]
#[case::read_to_its_end(usize::MAX, 1)]
#[case::dropped_before_its_end(1, 2)]
#[tokio::test]
async fn a_stream_fills_the_cache_only_once_it_is_read_to_its_end(
    cache: Arc<dyn ResponseCacheService>,
    #[case] read: usize,
    #[case] provider_calls: usize,
) {
    use futures_util::StreamExt;
    use litellm_inference_messages::{MessagesCall, MessagesCallResponse};
    let streamed = || {
        wiremock::ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(STREAMED)
    };
    let upstream = support::upstream([streamed(), streamed()]).await;
    let hooks = ChangingHooks::default();
    let route = support::messages_route(litellm_inference_testing::no_secrets())
        .with_cache(ScopedCache::new(cache, CacheScope::Shared));
    let request = || {
        MessagesCall {
        body: serde_json::from_value(json!({"model": "claude-haiku-5-5", "stream": true, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})).unwrap(),
        api_key: Some("provider-key".into()),
        api_base: Some(upstream.uri()),
        custom_llm_provider: Some("anthropic".into()),
        litellm_params: Default::default(),
        extra_headers: None,
        provider_specific_header: None,
        timeout: None,
        shaping: Default::default(),
    }
    };
    let MessagesCallResponse::Stream { chunks, .. } =
        route.execute(request(), &hooks, None).await.unwrap()
    else {
        panic!("expected a stream");
    };
    let delivered: Vec<_> = chunks.take(read).collect().await;
    drop(delivered);

    let second = route.execute(request(), &hooks, None).await.unwrap();
    let MessagesCallResponse::Stream { chunks, .. } = second else {
        panic!("expected a stream");
    };
    let _: Vec<_> = chunks.collect().await;

    assert_eq!(support::received(&upstream).await.len(), provider_calls);
}
