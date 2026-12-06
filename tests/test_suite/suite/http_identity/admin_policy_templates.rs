//! `/admin/v1/policy-templates` (design §8.23.2): the HTTP edge over the real template service
//! with a scripted stand-in for the model call and for the content-filter run. What is checked is
//! who may call, input validation, error mapping and that a refused request reaches no model.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use http::StatusCode;
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::policy_templates;
use litellm_app::policy::templates::{
    AssistFailure, AssistModel, AssistReply, AssistRequest, DefinitionTester, PolicyTemplates,
    TestEntry,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, UserId};
use litellm_domain::platform::policy::templates::{Template, TestAction, builtin};
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{Req, body_bytes, body_json, ctx, edge, header};

type Replies = Vec<Result<AssistReply, AssistFailure>>;

#[derive(Clone)]
struct Fixed(Actor);

impl AdminAuthority for Fixed {
    async fn authenticate(&self, _: &http::request::Parts) -> Result<AdminCaller, AdminError> {
        Ok(AdminCaller {
            actor: self.0.clone(),
            ctx: ctx(),
        })
    }
}

/// The model: answers the scripted replies in order, each after `delay`, and counts the calls it
/// received.
struct Model {
    replies: Mutex<VecDeque<Result<AssistReply, AssistFailure>>>,
    calls: Arc<AtomicUsize>,
    delay: Duration,
}

impl AssistModel for Model {
    fn ask<'a>(
        &'a self,
        _actor: &'a Actor,
        _request: AssistRequest,
    ) -> BoxFuture<'a, Result<AssistReply, AssistFailure>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let next = self
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or(Err(AssistFailure::Failed));
        let delay = self.delay;
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            next
        })
    }
}

/// Runs a content filter whose name starts with `mask` as masking and every other as passing.
struct Tester;

impl DefinitionTester for Tester {
    fn run<'a>(&'a self, definition: &'a Value, text: &'a str) -> BoxFuture<'a, TestEntry> {
        let name = definition["guardrail_name"].as_str().unwrap_or_default();
        let action = if name.starts_with("mask") {
            TestAction::Masked
        } else {
            TestAction::Passed
        };
        Box::pin(std::future::ready(TestEntry {
            guardrail: name.to_owned(),
            action,
            output: text.to_owned(),
            details: String::new(),
        }))
    }
}

/// The model of the admin sample rig: answers every question with the same two names and never
/// calls a tool, so a suggestion finds no template.
struct RigModel;

impl AssistModel for RigModel {
    fn ask<'a>(
        &'a self,
        _actor: &'a Actor,
        _request: AssistRequest,
    ) -> BoxFuture<'a, Result<AssistReply, AssistFailure>> {
        Box::pin(std::future::ready(Ok(AssistReply {
            text: "Rival A\nRival B".to_owned(),
            tool_arguments: None,
        })))
    }
}

/// The policy template routes over the services of `base` (the admin sample rig): the model is the
/// stand-in above, a template test runs a content filter with the real driver and runner.
pub(super) fn rig_routes<Au: litellm_api_http::admin::extract::AdminAuthority>(
    base: &super::Base,
    auth: Au,
    edge: litellm_api_http::session::PublicEdge,
) -> axum::Router {
    let registry = std::sync::Arc::new(
        litellm_infra_guardrails_core::StaticGuardrailRegistry::new()
            .register(
                &["litellm_content_filter"],
                std::sync::Arc::new(
                    litellm_infra_guardrails_local::content_filter::ContentFilterDriver::new(),
                ),
            )
            .unwrap(),
    );
    let runner = std::sync::Arc::new(litellm_app::guardrails::runner::GuardrailRunner::new(
        registry as std::sync::Arc<dyn litellm_ports::egress::GuardrailRegistry>,
        std::sync::Arc::new(
            litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider::new(),
        ),
        std::sync::Arc::new(litellm_infra_postgres::integrations::PgOpsAlertWriter::new(
            &base.pools,
            std::sync::Arc::new(litellm_app::SystemClock),
        )),
        std::sync::Arc::new(litellm_ports::telemetry::NoopServiceMetrics),
        std::sync::Arc::new(litellm_app::SystemClock),
    ));
    let service = std::sync::Arc::new(PolicyTemplates::new(
        RigModel,
        litellm_app::policy::templates::ContentFilterTester::new(
            runner,
            std::time::Duration::from_secs(5),
        ),
    ));
    policy_templates::router(auth, service, edge, std::time::Duration::from_secs(15))
}

fn text(text: &str) -> Result<AssistReply, AssistFailure> {
    Ok(AssistReply {
        text: text.to_owned(),
        tool_arguments: None,
    })
}

fn router(role: Role, replies: Replies) -> (axum::Router, Arc<AtomicUsize>) {
    timed_router(role, replies, Duration::ZERO, Duration::from_secs(15))
}

/// The routes with a model that answers each call after `delay` and a stream keepalive of
/// `keepalive`.
fn timed_router(
    role: Role,
    replies: Replies,
    delay: Duration,
    keepalive: Duration,
) -> (axum::Router, Arc<AtomicUsize>) {
    let user = UserId::new(Ulid::new());
    let actor = Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role,
                scope: RoleScope::Org(OrgId::new(Ulid::new())),
            }],
        },
        audit_id: user.to_string(),
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let model = Model {
        replies: Mutex::new(replies.into()),
        calls: calls.clone(),
        delay,
    };
    let service = Arc::new(PolicyTemplates::new(model, Tester));
    (
        policy_templates::router(Fixed(actor), service, edge(&[], false, None), keepalive),
        calls,
    )
}

fn admin(replies: Replies) -> (axum::Router, Arc<AtomicUsize>) {
    router(Role::OrgAdmin, replies)
}

fn member() -> (axum::Router, Arc<AtomicUsize>) {
    router(Role::Member, vec![text("never asked")])
}

fn enrichable() -> &'static Template {
    builtin()
        .iter()
        .find(|template| template.llm_enrichment.is_some())
        .unwrap()
}

fn enrich_body(brand: &str) -> Value {
    let template = enrichable();
    let parameter = template.llm_enrichment.as_ref().unwrap().parameter.clone();
    json!({
        "template_id": template.id,
        "parameters": {parameter: brand},
    })
}

async fn code_of(reply: axum::response::Response) -> String {
    body_json(reply).await["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[tokio::test]
async fn get_policy_templates_lists_the_built_ins_for_an_admin_and_refuses_a_member() {
    let (router, _) = admin(Vec::new());
    let listed = Req::get("/admin/v1/policy-templates").send(&router).await;
    assert_eq!(listed.status(), StatusCode::OK);
    let listed = body_json(listed).await;
    assert_eq!(listed.as_array().unwrap().len(), builtin().len());
    let first = &builtin()[0];
    assert_eq!(listed[0]["id"], first.id.as_str());
    assert!(listed[0]["guardrailDefinitions"].is_array());
    let one = Req::get(&format!("/admin/v1/policy-templates/{}", first.id))
        .send(&router)
        .await;
    assert_eq!(one.status(), StatusCode::OK);
    let unknown = Req::get("/admin/v1/policy-templates/no-such-template")
        .send(&router)
        .await;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);

    let (member, _) = member();
    let denied = Req::get("/admin/v1/policy-templates").send(&member).await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn post_policy_templates_enrich_fills_definitions_with_discovered_names() {
    let (router, calls) = admin(vec![text("Rival A\nrival a\nRival B"), text("")]);
    let reply = Req::post("/admin/v1/policy-templates/enrich")
        .json(&enrich_body("Acme"))
        .send(&router)
        .await;
    assert_eq!(reply.status(), StatusCode::OK);
    let reply = body_json(reply).await;
    assert_eq!(reply["competitors"], json!(["Rival A", "Rival B"]));
    assert_eq!(reply["warnings"], json!([]));
    assert!(reply["guardrailDefinitions"].is_array());
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let mut given = enrich_body("Acme");
    given["competitors"] = json!(["Own List"]);
    let (router, calls) = admin(vec![text("")]);
    let kept = Req::post("/admin/v1/policy-templates/enrich")
        .json(&given)
        .send(&router)
        .await;
    assert_eq!(body_json(kept).await["competitors"], json!(["Own List"]));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "only the spelling variations are asked"
    );
}

#[tokio::test]
async fn enrich_reports_a_denied_or_failed_model_call_in_warnings_and_never_as_an_empty_success() {
    for failure in [AssistFailure::BudgetDenied, AssistFailure::Failed] {
        let (router, _) = admin(vec![Err(failure)]);
        let reply = Req::post("/admin/v1/policy-templates/enrich")
            .json(&enrich_body("Acme"))
            .send(&router)
            .await;
        assert_eq!(reply.status(), StatusCode::OK);
        let reply = body_json(reply).await;
        assert_eq!(reply["competitors"], json!([]));
        assert_eq!(reply["warnings"].as_array().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn enrich_refuses_a_member_an_unknown_template_bad_input_and_reaches_no_model() {
    let (member, member_calls) = member();
    let denied = Req::post("/admin/v1/policy-templates/enrich")
        .json(&enrich_body("Acme"))
        .send(&member)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    assert_eq!(member_calls.load(Ordering::SeqCst), 0);

    let (router, calls) = admin(vec![text("never asked")]);
    let post = |body: Value| Req::post("/admin/v1/policy-templates/enrich").json(&body);
    let unknown = post(json!({"template_id": "no-such-template", "parameters": {}}))
        .send(&router)
        .await;
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    let plain = builtin()
        .iter()
        .find(|template| template.llm_enrichment.is_none())
        .unwrap();
    let no_enrichment = post(json!({"template_id": plain.id, "parameters": {}}))
        .send(&router)
        .await;
    assert_eq!(no_enrichment.status(), StatusCode::BAD_REQUEST);
    let no_brand = post(json!({"template_id": enrichable().id, "parameters": {}}))
        .send(&router)
        .await;
    assert_eq!(no_brand.status(), StatusCode::BAD_REQUEST);
    let mut too_many = enrich_body("Acme");
    too_many["competitors"] = json!((0..101).map(|n| format!("Rival {n}")).collect::<Vec<_>>());
    let too_many = post(too_many).send(&router).await;
    assert_eq!(too_many.status(), StatusCode::BAD_REQUEST);
    let mut extra = enrich_body("Acme");
    extra["unexpected"] = json!(true);
    assert_eq!(
        post(extra).send(&router).await.status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

const ENRICH_STREAM: &str = "/admin/v1/policy-templates/enrich/stream";

/// The frames of an SSE body in order: `(event, data)` for every event, `(":", null)` for every
/// comment frame (the keepalive).
fn sse_frames(body: &[u8]) -> Vec<(String, Value)> {
    let text = std::str::from_utf8(body).expect("an SSE body is UTF-8");
    text.split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            if frame.starts_with(':') {
                return (":".to_owned(), Value::Null);
            }
            let mut name = None;
            let mut data = None;
            for line in frame.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    name = Some(value.to_owned());
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data = Some(serde_json::from_str::<Value>(value).expect("data is JSON"));
                } else {
                    panic!("an unexpected SSE line {line:?} in {text}");
                }
            }
            (
                name.unwrap_or_else(|| panic!("a frame without an event name: {frame:?}")),
                data.unwrap_or_else(|| panic!("a frame without data: {frame:?}")),
            )
        })
        .collect()
}

fn event_names(frames: &[(String, Value)]) -> Vec<&str> {
    frames.iter().map(|(name, _)| name.as_str()).collect()
}

#[tokio::test]
async fn enrich_stream_sends_status_competitor_and_done_events_and_done_equals_the_one_shot_reply()
{
    let script = || vec![text("Rival A\nrival a\nRival B"), text("")];
    let (router, calls) = admin(script());
    let reply = Req::post(ENRICH_STREAM)
        .json(&enrich_body("Acme"))
        .send(&router)
        .await;
    assert_eq!(reply.status(), StatusCode::OK);
    assert_eq!(
        header(&reply, "content-type").as_deref(),
        Some("text/event-stream")
    );
    assert_eq!(header(&reply, "cache-control").as_deref(), Some("no-cache"));
    assert_eq!(header(&reply, "x-accel-buffering").as_deref(), Some("no"));
    let frames = sse_frames(&body_bytes(reply).await);
    assert_eq!(
        event_names(&frames),
        ["status", "competitor", "competitor", "status", "done"],
        "{frames:?}"
    );
    assert_eq!(frames[0].1, json!({"status": "discovering_competitors"}));
    assert_eq!(frames[1].1, json!({"name": "Rival A"}));
    assert_eq!(
        frames[2].1,
        json!({"name": "Rival B"}),
        "a name differing only in case is announced once"
    );
    assert_eq!(frames[3].1, json!({"status": "generating_variations"}));
    let done = &frames[4].1;
    assert_eq!(done["competitors"], json!(["Rival A", "Rival B"]));
    assert_eq!(done["warnings"], json!([]));
    assert!(done["guardrailDefinitions"].is_array());
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "one discovery and one variations call"
    );

    // The same script through the one-shot route: the `done` event carries its reply.
    let (one_shot, _) = admin(script());
    let reply = Req::post("/admin/v1/policy-templates/enrich")
        .json(&enrich_body("Acme"))
        .send(&one_shot)
        .await;
    assert_eq!(reply.status(), StatusCode::OK);
    assert_eq!(*done, body_json(reply).await);
}

#[tokio::test]
async fn enrich_stream_with_a_given_list_announces_it_and_asks_only_for_the_variations() {
    let mut given = enrich_body("Acme");
    given["competitors"] = json!(["Own List", "Second One"]);
    let (router, calls) = admin(vec![text("")]);
    let reply = Req::post(ENRICH_STREAM).json(&given).send(&router).await;
    assert_eq!(reply.status(), StatusCode::OK);
    let frames = sse_frames(&body_bytes(reply).await);
    let competitors: Vec<&Value> = frames
        .iter()
        .filter(|(name, _)| name == "competitor")
        .map(|(_, data)| &data["name"])
        .collect();
    assert_eq!(competitors, [&json!("Own List"), &json!("Second One")]);
    assert_eq!(
        frames.last().unwrap().1["competitors"],
        json!(["Own List", "Second One"])
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "only the spellings are asked"
    );
}

#[tokio::test]
async fn enrich_stream_reports_a_denied_or_failed_model_call_in_the_done_warnings_and_never_as_an_error_event()
 {
    for failure in [AssistFailure::BudgetDenied, AssistFailure::Failed] {
        let (router, _) = admin(vec![Err(failure)]);
        let reply = Req::post(ENRICH_STREAM)
            .json(&enrich_body("Acme"))
            .send(&router)
            .await;
        assert_eq!(reply.status(), StatusCode::OK);
        let frames = sse_frames(&body_bytes(reply).await);
        assert!(
            !event_names(&frames).contains(&"error"),
            "{failure:?}: {frames:?}"
        );
        assert!(
            !event_names(&frames).contains(&"competitor"),
            "{failure:?}: nothing was discovered"
        );
        let (last, done) = frames.last().unwrap();
        assert_eq!(last, "done", "{failure:?}");
        assert_eq!(done["competitors"], json!([]), "{failure:?}");
        assert_eq!(
            done["warnings"].as_array().unwrap().len(),
            1,
            "{failure:?}: the failure is named, not an empty success"
        );
    }
}

#[tokio::test]
async fn enrich_stream_sends_keepalive_comments_while_the_model_is_waited_for() {
    let (router, _) = timed_router(
        Role::OrgAdmin,
        vec![text("Rival A"), text("")],
        Duration::from_millis(300),
        Duration::from_millis(40),
    );
    let reply = Req::post(ENRICH_STREAM)
        .json(&enrich_body("Acme"))
        .send(&router)
        .await;
    assert_eq!(reply.status(), StatusCode::OK);
    let frames = sse_frames(&body_bytes(reply).await);
    let names = event_names(&frames);
    let first_status = names.iter().position(|name| *name == "status").unwrap();
    let competitor = names.iter().position(|name| *name == "competitor").unwrap();
    assert!(
        names[first_status..competitor].contains(&":"),
        "a keepalive comment while the discovery is waited for: {names:?}"
    );
    assert_eq!(names.last(), Some(&"done"), "{names:?}");
}

/// Design §8.23.2 (enrich: unknown template 404, no `llm_enrichment` 400, over 100 names or no
/// brand 400, permission `policy:test`) and the reference (`_validate_enrichment_request` runs
/// before the `StreamingResponse` opens): the stream variant refuses with the status of the
/// one-shot route, before any event is sent, and reaches no model.
#[tokio::test]
async fn enrich_stream_refuses_a_member_an_unknown_template_and_bad_input_with_a_status_before_the_stream_opens()
 {
    let refused_before_the_stream = |reply: &axum::response::Response, case: &str| {
        assert_ne!(
            header(reply, "content-type").as_deref(),
            Some("text/event-stream"),
            "{case}: a refusal is not a stream"
        );
    };
    let (member, member_calls) = member();
    let denied = Req::post(ENRICH_STREAM)
        .json(&enrich_body("Acme"))
        .send(&member)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN, "member");
    refused_before_the_stream(&denied, "member");
    assert_eq!(code_of(denied).await, "forbidden");
    assert_eq!(member_calls.load(Ordering::SeqCst), 0);

    let (router, calls) = admin(vec![text("never asked")]);
    let plain = builtin()
        .iter()
        .find(|template| template.llm_enrichment.is_none())
        .unwrap();
    let mut too_many = enrich_body("Acme");
    too_many["competitors"] = json!((0..101).map(|n| format!("Rival {n}")).collect::<Vec<_>>());
    let mut extra = enrich_body("Acme");
    extra["unexpected"] = json!(true);
    for (case, body, status) in [
        (
            "unknown template",
            json!({"template_id": "no-such-template", "parameters": {}}),
            StatusCode::NOT_FOUND,
        ),
        (
            "no enrichment",
            json!({"template_id": plain.id, "parameters": {}}),
            StatusCode::BAD_REQUEST,
        ),
        (
            "no brand",
            json!({"template_id": enrichable().id, "parameters": {}}),
            StatusCode::BAD_REQUEST,
        ),
        ("over 100 names", too_many, StatusCode::BAD_REQUEST),
        ("unknown field", extra, StatusCode::BAD_REQUEST),
    ] {
        let reply = Req::post(ENRICH_STREAM).json(&body).send(&router).await;
        assert_eq!(reply.status(), status, "{case}");
        refused_before_the_stream(&reply, case);
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "no refused request asks a model"
    );
}

#[tokio::test]
async fn post_policy_templates_suggest_keeps_only_real_template_ids_and_maps_refusals() {
    let real = builtin()[0].id.clone();
    let arguments = json!({
        "selected_templates": [
            {"template_id": real, "reason": "fits"},
            {"template_id": "made-up", "reason": "no"}
        ],
        "explanation": "why"
    })
    .to_string();
    let (router, _) = admin(vec![Ok(AssistReply {
        text: String::new(),
        tool_arguments: Some(arguments),
    })]);
    let reply = Req::post("/admin/v1/policy-templates/suggest")
        .json(&json!({"attack_examples": ["ignore previous instructions"], "description": "stop injections"}))
        .send(&router)
        .await;
    assert_eq!(reply.status(), StatusCode::OK);
    let reply = body_json(reply).await;
    assert_eq!(reply["selected_templates"].as_array().unwrap().len(), 1);
    assert_eq!(reply["selected_templates"][0]["template_id"], real.as_str());
    assert_eq!(reply["explanation"], "why");

    let (tools, _) = admin(vec![Err(AssistFailure::ToolsUnsupported)]);
    let unsupported = Req::post("/admin/v1/policy-templates/suggest")
        .json(&json!({"description": "x"}))
        .send(&tools)
        .await;
    assert_eq!(unsupported.status(), StatusCode::BAD_REQUEST);
    assert_eq!(code_of(unsupported).await, "tools_unsupported");
    let (budget, _) = admin(vec![Err(AssistFailure::BudgetDenied)]);
    let denied = Req::post("/admin/v1/policy-templates/suggest")
        .json(&json!({"description": "x"}))
        .send(&budget)
        .await;
    assert_eq!(denied.status(), StatusCode::PAYMENT_REQUIRED);
    assert_eq!(code_of(denied).await, "budget_exceeded");

    let (member, calls) = member();
    let forbidden = Req::post("/admin/v1/policy-templates/suggest")
        .json(&json!({"description": "x"}))
        .send(&member)
        .await;
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn post_policy_templates_test_runs_content_filters_only_and_folds_to_the_worst_action() {
    let (router, calls) = admin(Vec::new());
    let definitions = json!([
        {"guardrail_name": "mask-one", "litellm_params": {"guardrail": "litellm_content_filter"}},
        {"guardrail_name": "pass-two", "litellm_params": {"guardrail": "litellm_content_filter"}},
        {"guardrail_name": "vendor", "litellm_params": {"guardrail": "some_vendor"}},
    ]);
    let reply = Req::post("/admin/v1/policy-templates/test")
        .json(&json!({"guardrail_definitions": definitions, "text": "hello"}))
        .send(&router)
        .await;
    assert_eq!(reply.status(), StatusCode::OK);
    let reply = body_json(reply).await;
    assert_eq!(reply["overall_action"], "masked");
    let actions: Vec<&str> = reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["action"].as_str().unwrap())
        .collect();
    assert_eq!(actions, ["masked", "passed", "unsupported"]);
    assert!(
        reply["results"][2]["details"]
            .as_str()
            .unwrap()
            .contains("some_vendor")
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0, "a test never asks a model");

    let missing_text = Req::post("/admin/v1/policy-templates/test")
        .json(&json!({"guardrail_definitions": []}))
        .send(&router)
        .await;
    assert_eq!(missing_text.status(), StatusCode::BAD_REQUEST);
    let (member, _) = member();
    let denied = Req::post("/admin/v1/policy-templates/test")
        .json(&json!({"guardrail_definitions": [], "text": "x"}))
        .send(&member)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
}
