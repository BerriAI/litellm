//! Gemini Interactions on the Gemini API and Vertex AI (design §8.18.3 A and D tables, appendix
//! A.1 `int`): the create, streamed create, background submit, poll, cancel and delete calls each
//! adapter sends, the usage it reads, and the cost bound. The bodies follow the reference
//! `litellm/llms/{gemini,vertex_ai}/interactions/transformation.py` and the Interactions OpenAPI
//! field list (https://ai.google.dev/static/api/interactions.openapi.json, Api-Revision
//! 2026-05-20), doc example, not recorded; served by the parent module's `Upstream` (narrow D2
//! exception). Live acceptance is debt in `docs/superpowers/live-acceptance-register.md`.

use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_infra_providers_google::interactions::{
    Target as InteractionTarget, interaction, interaction_id, usage_of, wire_body,
};
use litellm_infra_providers_google::{GoogleAdapter, GoogleNativeDeps};
use litellm_ports::provider::{
    CancelAck, DeleteOutcome, InteractionsProvider, JobPoll, JobTerminal, ProviderJobRef,
    ProviderPorts,
};
use litellm_protocol::interactions;

use super::super::wire::ScriptedDialer;
use super::*;

const VERTEX_COLLECTION: &str = "/v1beta1/projects/proj-1/locations/us-central1/interactions";

fn create_request(fields: Value) -> interactions::CreateRequest {
    let mut body = json!({"model": "client-group", "input": "Hello", "store": false});
    for (name, value) in fields.as_object().unwrap() {
        body[name] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

/// A completed interaction with cached, audio and thought tokens. Doc example, not recorded.
fn completed(id: &str) -> Value {
    json!({
        "id": id,
        "object": "interaction",
        "model": GEMINI_MODEL,
        "status": "completed",
        "outputs": [{"type": "text", "text": "Hi there"}],
        "usage": {
            "total_input_tokens": 100,
            "total_cached_tokens": 20,
            "total_output_tokens": 30,
            "total_thought_tokens": 5,
            "total_tokens": 135,
            "input_tokens_by_modality": [
                {"modality": "text", "tokens": 90},
                {"modality": "audio", "tokens": 10}
            ]
        }
    })
}

fn header<'a>(request: &'a Captured, name: &str) -> Option<&'a str> {
    request
        .headers
        .get(name)
        .map(|value| value.to_str().unwrap())
}

fn completed_usage(usage: &Usage) -> (u64, u64, u64, u64, u64, UsageSource) {
    (
        usage.input_uncached,
        usage.cache_read,
        usage.audio_in,
        usage.output_text,
        usage.output_reasoning,
        usage.usage_source,
    )
}

async fn gemini_create(
    upstream: &Upstream,
    request: interactions::CreateRequest,
) -> Result<
    litellm_ports::provider::Outcome<interactions::Response, interactions::StreamEvent>,
    UpstreamError,
> {
    let target = Target::gemini(&upstream.base());
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    GeminiAdapter::new(deps())
        .create(call(request, &view, &creds, &span))
        .await
}

#[tokio::test]
async fn gemini_create_sends_the_deployment_model_with_the_api_key_and_the_revision_header() {
    let upstream = Upstream::start(Reply::json(200, &completed("int_1"))).await;
    let request = create_request(json!({
        "response_mime_type": "application/json",
        "response_format": {"type": "object"},
        "generation_config": {"max_output_tokens": 64}
    }));
    let outcome = gemini_create(&upstream, request).await.unwrap();
    let Outcome::Complete(response, usage) = outcome else {
        panic!("a whole answer");
    };
    assert_eq!(response.id, "int_1");
    assert_eq!(
        completed_usage(&usage),
        (70, 20, 10, 30, 5, UsageSource::Upstream),
        "cached and audio tokens are taken out of the input"
    );
    let seen = upstream.only_request();
    assert_eq!(
        (
            seen.method.as_str(),
            seen.path.as_str(),
            seen.query.as_deref()
        ),
        ("POST", "/v1beta/interactions", None)
    );
    assert_eq!(header(&seen, "x-goog-api-key"), Some(API_KEY));
    assert_eq!(header(&seen, "api-revision"), Some("2026-05-20"));
    assert_eq!(header(&seen, "authorization"), None);
    assert_eq!(
        seen.body["model"],
        json!(GEMINI_MODEL),
        "never the client's name"
    );
    assert_eq!(seen.body["store"], json!(false));
    assert_eq!(
        seen.body["response_format"],
        json!({"type": "text", "mime_type": "application/json", "schema": {"type": "object"}}),
        "response_mime_type is folded into response_format"
    );
    assert!(seen.body.get("response_mime_type").is_none());
    assert_eq!(
        seen.body["generation_config"],
        json!({"max_output_tokens": 64})
    );
}

#[tokio::test]
async fn gemini_streamed_create_reads_events_until_completed_and_settles_their_usage() {
    let frames = vec![
        format!(
            "data: {}",
            json!({"event_type": "interaction.created", "interaction_id": "int_2"})
        ),
        format!(
            "data: {}",
            json!({"event_type": "step.delta", "interaction_id": "int_2", "delta": {"type": "text", "text": "Hi"}})
        ),
        format!(
            "data: {}",
            json!({"event_type": "interaction.completed", "interaction_id": "int_2",
                   "interaction": {"id": "int_2", "status": "completed", "usage": completed("int_2")["usage"]}})
        ),
    ];
    let upstream = Upstream::start(Reply::sse(&frames)).await;
    let outcome = gemini_create(&upstream, create_request(json!({"stream": true}))).await;
    let mut kinds = Vec::new();
    let mut usage = None;
    for item in items(outcome).await {
        match item.unwrap() {
            StreamItem::Event(event) => kinds.push(event.kind),
            StreamItem::Usage(found) => usage = Some(found),
        }
    }
    assert_eq!(
        kinds,
        ["interaction.created", "step.delta", "interaction.completed"]
    );
    assert_eq!(
        completed_usage(&usage.unwrap()),
        (70, 20, 10, 30, 5, UsageSource::Upstream)
    );
    let seen = upstream.only_request();
    assert_eq!(seen.path, "/v1beta/interactions");
    assert_eq!(seen.query.as_deref(), Some("alt=sse"));
    assert_eq!(seen.body["stream"], json!(true));
}

#[tokio::test]
async fn a_stream_cut_before_completed_is_truncated_and_an_error_event_fails_it() {
    let cut = vec![format!(
        "data: {}",
        json!({"event_type": "step.delta", "delta": {"type": "text", "text": "Hi"}})
    )];
    let upstream = Upstream::start(Reply::sse(&cut)).await;
    let outcome = gemini_create(&upstream, create_request(json!({"stream": true}))).await;
    let last = items(outcome).await.pop().unwrap().unwrap_err();
    assert_eq!(
        (last.class, last.sent),
        (UpstreamErrorClass::Connection, true)
    );

    let failing = vec![format!(
        "data: {}",
        json!({"event_type": "error", "error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
    )];
    let upstream = Upstream::start(Reply::sse(&failing)).await;
    let outcome = gemini_create(&upstream, create_request(json!({"stream": true}))).await;
    let error = items(outcome).await.pop().unwrap().unwrap_err();
    assert_eq!(error.status, Some(429));
    assert_eq!(error.provider_code.as_deref(), Some("RESOURCE_EXHAUSTED"));
}

#[tokio::test]
async fn a_call_refuses_an_agent_or_a_background_run_before_anything_is_sent() {
    let upstream = Upstream::start(Reply::json(200, &completed("int_3"))).await;
    for fields in [
        json!({"agent": "deep-research", "model": null}),
        json!({"background": true}),
    ] {
        let error = gemini_create(&upstream, create_request(fields.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{fields}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn vertex_create_addresses_the_project_and_location_with_the_access_token() {
    let upstream = Upstream::start(Reply::json(200, &completed("int_4"))).await;
    let target = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let outcome = VertexAdapter::new(deps())
        .create(call(create_request(json!({})), &view, &creds, &span))
        .await
        .unwrap();
    assert!(matches!(outcome, Outcome::Complete(..)));
    let seen = upstream.only_request();
    assert_eq!(
        (seen.method.as_str(), seen.path.as_str()),
        ("POST", VERTEX_COLLECTION)
    );
    assert_eq!(
        header(&seen, "authorization"),
        Some(format!("Bearer {TOKEN}").as_str())
    );
    assert_eq!(header(&seen, "api-revision"), None);
    assert_eq!(seen.body["model"], json!(GEMINI_MODEL));
}

#[tokio::test]
async fn vertex_interactions_refuse_a_claude_deployment_and_a_foreign_host_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &completed("int_5"))).await;
    let claude = Target::vertex(&upstream.base(), CLAUDE_MODEL, &[]);
    let (view, span, creds) = (claude.view(), tracing::Span::none(), bearer());
    let error = VertexAdapter::new(deps())
        .create(call(create_request(json!({})), &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    let foreign = Target::vertex("https://example.com", GEMINI_MODEL, &[]);
    let view = foreign.view();
    let error = VertexAdapter::new(deps())
        .create(call(create_request(json!({})), &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false),
        "the access token never leaves for a host that is not Google's"
    );
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn a_background_agent_run_is_submitted_polled_cancelled_and_deleted_by_its_id() {
    let id = "int_bg_7";
    let running = json!({"id": id, "status": "in_progress"});
    let routes = vec![
        Route {
            method: "POST",
            path: "/v1beta/interactions".to_owned(),
            query: None,
            reply: Reply::json(200, &running),
        },
        Route {
            method: "GET",
            path: format!("/v1beta/interactions/{id}"),
            query: None,
            reply: Reply::json(200, &completed(id)),
        },
        Route {
            method: "POST",
            path: format!("/v1beta/interactions/{id}/cancel"),
            query: None,
            reply: Reply::json(
                409,
                &json!({"error": {"code": 409, "status": "FAILED_PRECONDITION"}}),
            ),
        },
        Route {
            method: "DELETE",
            path: format!("/v1beta/interactions/{id}"),
            query: None,
            reply: Reply::json(404, &json!({"error": {"code": 404}})),
        },
    ];
    let upstream = Upstream::routed(routes).await;
    let agent_row = row("gemini", &upstream.base(), "deep-research-pro", &[]);
    let target = Target::of(agent_row);
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    let adapter = GeminiAdapter::new(deps());
    let request = create_request(json!({
        "model": null, "agent": "client-agent", "background": true, "store": true
    }));
    let job = adapter
        .submit(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(job.expose(), id);
    let submitted = upstream.seen.lock().unwrap()[0].clone();
    assert_eq!(submitted.body["agent"], json!("deep-research-pro"));
    assert!(submitted.body.get("model").is_none());
    assert_eq!(submitted.body["background"], json!(true));

    let JobPoll::Terminal(status, JobTerminal::Completed) =
        adapter.poll(&view, &creds, &job).await.unwrap()
    else {
        panic!("a completed interaction is terminal");
    };
    let usage = adapter
        .finalize(&view, &creds, &job, &status)
        .await
        .unwrap();
    assert_eq!(
        completed_usage(&usage),
        (70, 20, 10, 30, 5, UsageSource::Upstream)
    );
    assert_eq!(
        adapter.cancel(&view, &creds, &job).await.unwrap(),
        CancelAck::AlreadyTerminal
    );
    assert_eq!(
        adapter.delete(&view, &creds, &job).await.unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let gone = ProviderJobRef::new("int_missing");
    assert!(matches!(
        adapter.poll(&view, &creds, &gone).await.unwrap(),
        JobPoll::NotFound
    ));
}

#[tokio::test]
async fn vertex_cancels_with_the_colon_action_of_the_interaction() {
    let id = "int_v_1";
    let routes = vec![Route {
        method: "POST",
        path: format!("{VERTEX_COLLECTION}/{id}:cancel"),
        query: None,
        reply: Reply::json(200, &json!({"id": id, "status": "cancelled"})),
    }];
    let upstream = Upstream::routed(routes).await;
    let target = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    let (view, creds) = (target.view(), bearer());
    let ack = VertexAdapter::new(deps())
        .cancel(&view, &creds, &ProviderJobRef::new(id))
        .await
        .unwrap();
    assert_eq!(ack, CancelAck::Accepted);
}

#[tokio::test]
async fn an_unaddressable_interaction_id_is_refused_and_never_reaches_a_url() {
    for id in ["", ".", "..", "a/b", "a?b", "a b", "a%2Fb"] {
        assert_eq!(interaction_id(id), None, "{id:?}");
    }
    assert_eq!(interaction_id("v1_Abc-9.x="), Some("v1_Abc-9.x="));
    let answer = json!({"id": "../admin", "status": "completed"});
    let error = interaction(answer.to_string().as_bytes()).unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    let upstream = Upstream::start(Reply::json(200, &completed("x"))).await;
    let target = Target::gemini(&upstream.base());
    let (view, creds) = (target.view(), api_key());
    let error = GeminiAdapter::new(deps())
        .poll(&view, &creds, &ProviderJobRef::new("../batches"))
        .await
        .unwrap_err();
    assert!(!error.sent);
    assert_eq!(upstream.requests(), 0);
}

#[test]
fn agent_config_is_refused_under_reject_and_left_out_under_drop_unless_an_agent_has_a_typed_one() {
    let request = create_request(json!({"agent_config": {"thinking": true}}));
    let model = InteractionTarget::Model(GEMINI_MODEL);
    let refused = wire_body(&request, model, UnsupportedPolicy::Reject).unwrap_err();
    assert_eq!(
        (refused.class, refused.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    let dropped = wire_body(&request, model, UnsupportedPolicy::Drop).unwrap();
    assert!(dropped.get("agent_config").is_none());
    let typed = create_request(json!({"agent_config": {"type": "deep-research"}}));
    let agent = wire_body(
        &typed,
        InteractionTarget::Agent("deep-research-pro"),
        UnsupportedPolicy::Reject,
    )
    .unwrap();
    assert_eq!(agent["agent_config"], json!({"type": "deep-research"}));
    assert_eq!(agent["agent"], json!("deep-research-pro"));
    assert!(agent.get("model").is_none());
}

#[test]
fn an_inconsistent_interaction_usage_is_unreadable() {
    let read = |usage: Value| usage_of(&serde_json::from_value(usage).unwrap());
    for usage in [
        json!({"total_output_tokens": 3}),
        json!({"total_input_tokens": 5, "total_cached_tokens": 6}),
        json!({"total_input_tokens": 5, "input_tokens_by_modality": [{"modality": "audio", "tokens": 6}]}),
        json!({"total_input_tokens": 5, "input_tokens_by_modality": [{"modality": "audio"}]}),
        json!({"total_input_tokens": 5, "input_tokens_by_modality": {"audio": 1}}),
    ] {
        let error = read(usage.clone()).unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{usage}"
        );
    }
    let usage = read(json!({"total_input_tokens": 5, "total_tool_use_tokens": 2,
                            "total_reasoning_tokens": 4}))
    .unwrap();
    assert_eq!(
        (usage.input_uncached, usage.output_reasoning),
        (7, 4),
        "the tool-use prompt is input outside the total"
    );
}

/// The gemini provider as `all` registers it: the Gemini API adapter joined with the native one,
/// whose bound covers every family body.
pub(super) fn joined_gemini() -> ProviderPorts {
    let google = deps();
    let native = GoogleNativeDeps {
        http: google.http.clone(),
        global_policy: google.global_policy.clone(),
        sockets: Arc::new(ScriptedDialer::default()),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
    };
    GeminiAdapter::new(google)
        .ports()
        .join(GoogleAdapter::new(native).ports())
}

fn frozen_interaction(body: Value) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Interactions(create_request(body)),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

#[test]
fn the_interactions_bound_is_the_window_in_and_the_cap_out_and_built_in_tools_are_unboundable() {
    let gemini = joined_gemini();
    let target = Target::gemini("http://127.0.0.1:1");
    let bound = |body: Value| {
        gemini
            .bound
            .bound(&target.view(), &frozen_interaction(body), &price())
    };
    let (input, output) =
        units_of(&bound(json!({"generation_config": {"max_output_tokens": 100}})).unwrap());
    assert_eq!(input, Some(Quantity::from_u64(1_048_576)));
    assert_eq!(output, Some(Quantity::from_u64(100)));
    let search = bound(json!({"tools": [{"type": "google_search"}]})).unwrap_err();
    assert_eq!(
        (search.unit, search.reason),
        ("server_tool_calls", "unbounded")
    );
    let agent = bound(json!({"agent": "deep-research", "model": null})).unwrap_err();
    assert_eq!((agent.unit, agent.reason), ("agent_cost", "unbounded"));

    let vertex = Target::vertex("http://127.0.0.1:1", GEMINI_MODEL, &[]);
    let thinking = VertexAdapter::new(deps())
        .bound(
            &vertex.view(),
            &frozen_interaction(json!({"generation_config": {"max_output_tokens": 100}})),
            &price(),
        )
        .unwrap_err();
    assert_eq!(
        (thinking.unit, thinking.reason),
        ("output_reasoning", "reasoning_not_in_cap"),
        "Vertex does not count thoughts in the cap"
    );
}

/// Ruling 118: an unpriced model is refused for its price under every scope before an agent or a
/// built-in tool makes the interaction unboundable (a reason a soft budget would admit).
#[test]
fn an_interaction_on_an_unpriced_model_is_refused_for_its_price_before_an_agent_or_a_tool() {
    let gemini = joined_gemini();
    let unpriced = Target::of(row(
        "gemini",
        "http://127.0.0.1:1",
        "no-such-model-anywhere",
        &[],
    ));
    for body in [
        json!({"agent": "deep-research", "model": null}),
        json!({"tools": [{"type": "google_search"}]}),
    ] {
        let refused = gemini
            .bound
            .bound(&unpriced.view(), &frozen_interaction(body), &price())
            .unwrap_err();
        assert_eq!((refused.unit, refused.reason), ("cost", "price_missing"));
        assert!(refused.refused_under_every_scope());
    }
}

#[test]
fn both_adapters_declare_interactions_for_a_gemini_model_only() {
    let gemini = Target::gemini("http://127.0.0.1:1");
    let caps = GeminiAdapter::new(deps()).capabilities(&gemini.view());
    assert!(caps.native.contains(Protocol::Interactions));
    let vertex = Target::vertex("http://127.0.0.1:1", GEMINI_MODEL, &[]);
    let caps = VertexAdapter::new(deps()).capabilities(&vertex.view());
    assert!(caps.native.contains(Protocol::Interactions));
    let claude = Target::vertex("http://127.0.0.1:1", CLAUDE_MODEL, &[]);
    let caps = VertexAdapter::new(deps()).capabilities(&claude.view());
    assert!(!caps.native.contains(Protocol::Interactions));
}

#[tokio::test]
async fn a_whole_answer_without_usage_is_unreadable_and_never_settles_at_zero() {
    let mut bare = completed("int_6");
    bare.as_object_mut().unwrap().remove("usage");
    let upstream = Upstream::start(Reply::json(200, &bare)).await;
    let error = gemini_create(&upstream, create_request(json!({})))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}
