//! `/admin/v1/policy-templates` (design §8.23.2): the HTTP edge over the real template service
//! with a scripted stand-in for the model call and for the content-filter run. What is checked is
//! who may call, input validation, error mapping and that a refused request reaches no model.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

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

use super::{Req, body_json, ctx, edge};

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

/// The model: answers the scripted replies in order and counts the calls it received.
struct Model {
    replies: Mutex<VecDeque<Result<AssistReply, AssistFailure>>>,
    calls: Arc<AtomicUsize>,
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
        Box::pin(std::future::ready(next))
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
    };
    let service = Arc::new(PolicyTemplates::new(model, Tester));
    (
        policy_templates::router(
            Fixed(actor),
            service,
            edge(&[], false, None),
            std::time::Duration::from_secs(15),
        ),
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
