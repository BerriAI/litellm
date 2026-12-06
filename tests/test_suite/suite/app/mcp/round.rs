//! The tool loop's model on the real call pipeline (plan P7 Task 37): rounds share one request id
//! and each is its own operation under `part_index = round`.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use futures_util::StreamExt as _;

use futures_util::future::BoxFuture;
use litellm_app::auth::{Principal, RequestContext};
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::bridge::{LoopConfig, RoundFailure, RoundModel};
use litellm_app::mcp::call::{McpCallError, ToolCallOutcome, ToolCallRequest};
use litellm_app::mcp::catalog::CatalogTool;
use litellm_app::mcp::features::FeatureError;
use litellm_app::mcp::round::{
    AccessDenied, BridgeMcp, PipelineRoundModel, ToolLoopEntry, ToolLoopReply, ToolLoopService,
    ToolWire,
};
use litellm_domain::ids::RequestId;
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::session::RouteScope;
use litellm_infra_postgres::ids::to_uuid;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::Rig;
use crate::app::subcall::{drained, request, stocked};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

pub(crate) async fn principal_of(rig: &Rig) -> Arc<Principal> {
    let inbound = rig.inbound(json!({}), &[]);
    rig.services()
        .auth
        .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
        .await
        .unwrap()
}

fn messages() -> Vec<Value> {
    vec![json!({"role": "user", "content": "hello"})]
}

async fn model_of(
    rig: &Rig,
) -> (
    PipelineRoundModel<crate::app::inference::rig::Api>,
    RequestId,
) {
    let request_id = RequestId::from_ulid(Ulid::new());
    let model = PipelineRoundModel::new(
        rig.services(),
        principal_of(rig).await,
        &request("chat"),
        request_id,
        CancellationToken::new(),
    )
    .unwrap();
    (model, request_id)
}

pub(crate) async fn parts_in(pool: &sqlx::PgPool, request_id: RequestId) -> Vec<i64> {
    sqlx::query_scalar!(
        r#"SELECT part_index AS "part_index!" FROM spend_events WHERE request_id = $1 ORDER BY part_index"#,
        to_uuid(request_id.ulid())
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

async fn parts_of(rig: &Rig, request_id: RequestId) -> Vec<i64> {
    parts_in(rig.pg(), request_id).await
}

#[tokio::test]
async fn each_round_is_its_own_operation_under_one_request_id() {
    bounded(async {
        let rig = stocked("mcp_round_parts", Setup::default()).await;
        let (model, request_id) = model_of(&rig).await;
        for round in 0..3 {
            let reply = model.round(round, &messages(), &[]).await.unwrap();
            assert_eq!(reply.message["content"], "original");
        }
        drained(&rig).await;
        assert_eq!(parts_of(&rig, request_id).await, [0, 1, 2]);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 3);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_round_the_budget_cannot_hold_is_denied_and_earlier_rounds_stay_booked() {
    bounded(async {
        let rig = stocked(
            "mcp_round_budget",
            Setup {
                team_policy: Some(policy(Some(monthly("100.00")), None)),
                ..Setup::default()
            },
        )
        .await;
        let (model, request_id) = model_of(&rig).await;
        model.round(0, &messages(), &[]).await.unwrap();
        drained(&rig).await;
        sqlx::query!("UPDATE budget_accounts SET hard_limit = settled WHERE scope_kind = 'team'")
            .execute(rig.pg())
            .await
            .unwrap();
        let denied = model.round(1, &messages(), &[]).await;
        assert_eq!(denied, Err(RoundFailure::BudgetDenied));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(parts_of(&rig, request_id).await, [0]);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cancelled_loop_makes_no_call() {
    bounded(async {
        let rig = stocked("mcp_round_cancel", Setup::default()).await;
        let request_id = RequestId::from_ulid(Ulid::new());
        let cancel = CancellationToken::new();
        let model = PipelineRoundModel::new(
            rig.services(),
            principal_of(&rig).await,
            &request("chat"),
            request_id,
            cancel.clone(),
        )
        .unwrap();
        cancel.cancel();
        let outcome = model.round(0, &messages(), &[]).await;
        assert!(outcome.is_err());
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

/// Who the loop made of the caller, and every tool call it made.
type Seen = (http::HeaderMap, std::collections::HashSet<http::HeaderName>);

/// An MCP side with one tool `srv-search`, whose result is `result`. Optionally, once a call has
/// started, the team's hard budget is spent as soon as round 0 is settled.
pub(crate) struct ScriptedMcp {
    result: String,
    seen: std::sync::Mutex<Option<Seen>>,
    pub(crate) calls: std::sync::Mutex<Vec<ToolCallRequest>>,
    exhaust: std::sync::Mutex<Option<(sqlx::PgPool, RequestId)>>,
}

impl ScriptedMcp {
    pub(crate) fn new(result: &str) -> Arc<ScriptedMcp> {
        Arc::new(ScriptedMcp {
            result: result.to_owned(),
            seen: std::sync::Mutex::new(None),
            calls: std::sync::Mutex::new(Vec::new()),
            exhaust: std::sync::Mutex::new(None),
        })
    }
}

impl BridgeMcp for ScriptedMcp {
    fn principal<'a>(
        &'a self,
        _principal: Arc<Principal>,
        _ctx: &'a RequestContext,
        headers: http::HeaderMap,
        consumed: std::collections::HashSet<http::HeaderName>,
    ) -> BoxFuture<'a, Result<McpPrincipal, AccessDenied>> {
        Box::pin(async move {
            let mut principal = super::features::mcp_principal(TriState::Inherit);
            principal.headers = headers.clone();
            principal.consumed = consumed.clone();
            *self.seen.lock().unwrap() = Some((headers, consumed));
            Ok(principal)
        })
    }

    fn tools<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>> {
        Box::pin(async {
            Ok(vec![CatalogTool {
                server: litellm_domain::ids::McpServerId::new(Ulid::new()),
                name: "srv-search".to_owned(),
                description: None,
                input_schema: json!({ "type": "object" }),
            }])
        })
    }

    fn call<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
        request: ToolCallRequest,
        _cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>> {
        Box::pin(async move {
            self.calls.lock().unwrap().push(request);
            let exhaust = self.exhaust.lock().unwrap().take();
            if let Some((pool, request_id)) = exhaust {
                // The tool runs after round 0 returned; wait for its settlement, then spend the
                // budget the next round would need.
                for _ in 0..100 {
                    if !parts_in(&pool, request_id).await.is_empty() {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
                sqlx::query!(
                    "UPDATE budget_accounts SET hard_limit = settled WHERE scope_kind = 'team'"
                )
                .execute(&pool)
                .await
                .unwrap();
            }
            Ok(ToolCallOutcome {
                content: json!({ "content": [{ "type": "text", "text": self.result }] }),
                is_error: false,
                usage: litellm_app::mcp::call::ToolUsage {
                    server: litellm_domain::ids::McpServerId::new(Ulid::new()),
                    tool: litellm_domain::ids::McpToolId::new(Ulid::new()),
                    calls: 1,
                    cost: litellm_domain::money::Money::ZERO,
                },
                diagnostics: None,
            })
        })
    }
}

fn tool_call(id: &str) -> Value {
    json!({ "id": id, "type": "function", "function": { "name": "srv-search", "arguments": "{}" } })
}

pub(crate) fn calling_message(ids: &[&str]) -> Value {
    json!({
        "role": "assistant",
        "content": null,
        "tool_calls": ids.iter().map(|id| tool_call(id)).collect::<Vec<_>>(),
    })
}

fn loop_body(stream: bool) -> Value {
    let mut body = serde_json::to_value(request("chat")).unwrap();
    body["messages"] = json!(messages());
    body["tools"] = json!([{
        "type": "mcp", "server_url": "litellm_proxy", "require_approval": "never",
    }]);
    if stream {
        body["stream"] = json!(true);
    }
    body
}

pub(crate) fn service(
    rig: &Rig,
    mcp: &Arc<ScriptedMcp>,
) -> Arc<ToolLoopService<crate::app::inference::rig::Api>> {
    Arc::new(ToolLoopService::new(
        rig.services(),
        Arc::clone(mcp) as Arc<dyn BridgeMcp>,
        "https://gw.example.com".to_owned(),
        LoopConfig::default(),
    ))
}

/// The `litellm_tool_event` objects of a streamed loop, in order.
async fn tool_events(reply: ToolLoopReply) -> Vec<Value> {
    let ToolLoopReply::Stream(frames) = reply else {
        panic!("the loop was streamed");
    };
    frames
        .collect::<Vec<_>>()
        .await
        .iter()
        .filter_map(|frame| {
            let text = std::str::from_utf8(frame).ok()?;
            let data = text.strip_prefix("data: ")?;
            serde_json::from_str::<Value>(data.trim_end())
                .ok()?
                .get("litellm_tool_event")
                .cloned()
        })
        .collect()
}

#[tokio::test]
async fn gateway_credentials_and_cookies_are_consumed_and_never_forwardable_to_tool_servers() {
    bounded(async {
        let rig = stocked("mcp_loop_credentials", Setup::default()).await;
        let inbound = rig.inbound(
            loop_body(false),
            &[
                ("authorization", "Bearer gateway-secret"),
                ("x-litellm-api-key", "gateway-secret"),
                ("cookie", "session=abc"),
                ("x-tenant", "acme"),
            ],
        );
        let mcp = ScriptedMcp::new("found");
        let service = service(&rig, &mcp);
        assert!(service.wants(&inbound.body));
        let reply = service
            .serve(ToolWire::Chat, principal_of(&rig).await, inbound)
            .await
            .unwrap();
        assert!(matches!(reply, ToolLoopReply::Complete(_)));
        let (headers, consumed) = mcp.seen.lock().unwrap().take().unwrap();
        for name in ["authorization", "x-litellm-api-key", "cookie"] {
            assert!(
                !headers.contains_key(name),
                "{name} must not be forwardable"
            );
            assert!(
                consumed.contains(&http::HeaderName::from_static(name)),
                "{name} must be consumed"
            );
        }
        assert_eq!(headers.get("x-tenant").unwrap(), "acme");
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn each_tool_call_is_its_own_operation_and_each_round_a_separate_attempt_sequence() {
    bounded(async {
        let rig = stocked("mcp_loop_operations", Setup::default()).await;
        rig.stub
            .answers
            .lock()
            .unwrap()
            .push_back(calling_message(&["c1", "c2"]));
        let inbound = rig.inbound(loop_body(false), &[]);
        let request_id = inbound.request_id;
        let mcp = ScriptedMcp::new("found");
        let reply = service(&rig, &mcp)
            .serve(ToolWire::Chat, principal_of(&rig).await, inbound)
            .await
            .unwrap();
        let ToolLoopReply::Complete(response) = reply else {
            panic!("the loop was not streamed");
        };
        assert_eq!(response["choices"][0]["message"]["content"], "original");
        assert_eq!(
            mcp.calls.lock().unwrap().len(),
            2,
            "one tool operation per call"
        );
        drained(&rig).await;
        assert_eq!(parts_of(&rig, request_id).await, [0, 1]);
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2);
        let rounds = response["usage"]["litellm_rounds"].as_object().unwrap();
        assert_eq!(
            rounds.keys().map(String::as_str).collect::<Vec<_>>(),
            ["0", "1"],
            "the response lists each round"
        );
        assert_eq!(rounds["0"]["tool_calls"], 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn hard_budget_exhaustion_mid_loop_returns_402_for_the_next_round_and_keeps_settled_rounds() {
    bounded(async {
        let rig = stocked(
            "mcp_loop_budget",
            Setup {
                team_policy: Some(policy(Some(monthly("100.00")), None)),
                ..Setup::default()
            },
        )
        .await;
        rig.stub
            .answers
            .lock()
            .unwrap()
            .push_back(calling_message(&["c1"]));
        let inbound = rig.inbound(loop_body(false), &[]);
        let mcp = ScriptedMcp::new("found");
        *mcp.exhaust.lock().unwrap() = Some((rig.pg().clone(), inbound.request_id));
        let request_id = inbound.request_id;
        let outcome = service(&rig, &mcp)
            .serve(ToolWire::Chat, principal_of(&rig).await, inbound)
            .await;
        let Err(error) = outcome else {
            panic!("the second round must be refused");
        };
        assert!(
            matches!(
                error,
                litellm_app::error::AppError::Admission(
                    litellm_app::admission::AdmissionFailure::BudgetExceeded { .. }
                )
            ),
            "the client gets the budget refusal itself: {error:?}"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(parts_of(&rig, request_id).await, [0]);
        rig.close().await;
    })
    .await;
}

/// A guardrail driver that blocks a request whose text holds `BLOCKME` and allows the rest.
pub(crate) struct BlockMarker;

impl litellm_ports::guardrail::GuardrailDriver for BlockMarker {
    fn name(&self) -> &'static str {
        "loop_probe"
    }

    fn supported_modes(&self) -> litellm_ports::guardrail::ModeSet {
        litellm_ports::guardrail::ModeSet::of(&[litellm_domain::guardrails::Mode::PreCall])
    }

    fn capabilities(&self) -> litellm_ports::guardrail::Capabilities {
        litellm_ports::guardrail::Capabilities::default()
    }

    fn metering(
        &self,
        _cfg: &litellm_ports::guardrail::ResolvedGuardrail,
    ) -> litellm_ports::guardrail::DriverMetering {
        litellm_ports::guardrail::DriverMetering::Unmetered(
            litellm_ports::guardrail::Unmetered::InProcess,
        )
    }

    fn check<'a>(
        &'a self,
        cx: &'a litellm_ports::guardrail::GuardrailCx<'a>,
    ) -> BoxFuture<
        'a,
        Result<
            litellm_domain::guardrails::verdict::Verdict,
            litellm_domain::guardrails::failure::DriverFailure,
        >,
    > {
        use litellm_domain::guardrails::verdict::{
            BlockPresentation, BlockStatus, Blocked, Verdict,
        };
        Box::pin(async move {
            if cx
                .input
                .texts
                .iter()
                .any(|text| text.text.contains("BLOCKME"))
            {
                return Ok(Verdict::Block(Blocked {
                    guardrail: "loop_probe".to_owned(),
                    reason: "refused".to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }));
            }
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a litellm_ports::guardrail::ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), litellm_ports::integration::ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Mounts `BlockMarker` on the rig's key and wires the real binder over it.
pub(crate) async fn guard_key(rig: &mut Rig) {
    use crate::app::guardrails::binder::{publish_all, wire_with};
    use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
    let id = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            name: "loop_probe".to_owned(),
            driver: "loop_probe".to_owned(),
            owner_org: Some(rig.stack.fx.org),
            group_name: None,
            default_on: false,
            enforced: false,
            priority: 0,
            weight: 1,
            status: "active".to_owned(),
            modes: vec!["pre_call".to_owned()],
        },
    )
    .await
    .unwrap();
    GuardrailFixture::mount(rig.pg(), "key", rig.stack.key.key.ulid(), id)
        .await
        .unwrap();
    // A guardrail mounted on a key is a scoped one: the license grants it.
    rig.stack.licensing.grant(&["scoped_guardrails"]).await;
    publish_all(rig).await;
    wire_with(
        rig,
        (
            litellm_infra_guardrails_core::StaticGuardrailRegistry::new()
                .register(&["loop_probe"], Arc::new(BlockMarker))
                .unwrap(),
            Arc::new(litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider::new()),
        ),
        (
            Arc::new(litellm_app::guardrails::binder::NoModelCalls),
            None,
        ),
    );
}

#[tokio::test]
async fn a_block_guardrail_on_a_later_round_refuses_that_round_and_keeps_earlier_rounds() {
    bounded(async {
        let mut rig = stocked("mcp_loop_guard_block", Setup::default()).await;
        guard_key(&mut rig).await;
        rig.stub
            .answers
            .lock()
            .unwrap()
            .push_back(calling_message(&["c1"]));
        let inbound = rig.inbound(loop_body(false), &[]);
        let request_id = inbound.request_id;
        let mcp = ScriptedMcp::new("BLOCKME");
        let outcome = service(&rig, &mcp)
            .serve(ToolWire::Chat, principal_of(&rig).await, inbound)
            .await;
        let Err(error) = outcome else {
            panic!("round 1 carries the tool result the guardrail blocks");
        };
        assert!(
            matches!(error, litellm_app::error::AppError::GuardrailBlocked(_)),
            "{error:?}"
        );
        drained(&rig).await;
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "round 1 reached no model"
        );
        assert_eq!(
            parts_of(&rig, request_id).await,
            [0],
            "round 0 stays settled"
        );
        rig.close().await;
    })
    .await;
}

/// A binder that binds nothing but cannot tell that nothing applies.
struct Unknown;

impl litellm_app::guardrails::binder::GuardrailBinder for Unknown {
    fn bind<'a>(
        &'a self,
        _ctx: &'a litellm_app::guardrails::binder::BindCtx<'a>,
    ) -> BoxFuture<
        'a,
        Result<
            litellm_app::guardrails::binder::BoundGuardrails,
            litellm_app::guardrails::resolver::GuardrailBindError,
        >,
    > {
        Box::pin(async { Ok(litellm_app::guardrails::binder::BoundGuardrails::none()) })
    }
}

async fn streamed_events(rig: &Rig) -> Vec<Value> {
    rig.stub
        .answers
        .lock()
        .unwrap()
        .push_back(calling_message(&["c1"]));
    let mcp = ScriptedMcp::new("secret-result");
    let reply = service(rig, &mcp)
        .serve(
            ToolWire::Chat,
            principal_of(rig).await,
            rig.inbound(loop_body(true), &[]),
        )
        .await
        .unwrap();
    tool_events(reply).await
}

#[tokio::test]
async fn tool_events_stream_their_content_only_when_no_guardrail_applies() {
    bounded(async {
        let rig = stocked("mcp_loop_events_free", Setup::default()).await;
        let events = streamed_events(&rig).await;
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(events[0]["type"], "tool_call");
        assert_eq!(events[1]["type"], "tool_result");
        assert_eq!(events[1]["content"], "secret-result");
        assert_eq!(events[1]["withheld"], false);
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn tool_events_are_withheld_when_a_guardrail_is_bound() {
    bounded(async {
        let mut rig = stocked("mcp_loop_events_bound", Setup::default()).await;
        guard_key(&mut rig).await;
        let events = streamed_events(&rig).await;
        assert_eq!(events.len(), 2, "{events:?}");
        for event in &events {
            assert_eq!(event["withheld"], true);
        }
        assert_eq!(events[1]["content"], "");
        assert_eq!(events[0]["arguments"], "");
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn tool_events_are_withheld_when_the_guardrails_cannot_be_resolved() {
    bounded(async {
        let rig = stocked("mcp_loop_events_unknown", Setup::default()).await;
        rig.guardrails.install(Arc::new(Unknown));
        let events = streamed_events(&rig).await;
        assert_eq!(events.len(), 2, "{events:?}");
        for event in &events {
            assert_eq!(event["withheld"], true);
        }
        assert_eq!(events[1]["content"], "");
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_responses_loop_runs_rounds_under_one_request_with_function_items() {
    bounded(async {
        let rig = stocked("mcp_loop_responses", Setup::default()).await;
        let body = json!({
            "model": "chat",
            "input": "hello",
            "tools": [{ "type": "mcp", "server_url": "litellm_proxy", "require_approval": "never" }],
        });
        let inbound = rig.inbound(body, &[]);
        let mcp = ScriptedMcp::new("found");
        let service = service(&rig, &mcp);
        assert!(service.wants(&inbound.body));
        let ToolLoopReply::Complete(response) = service
            .serve(ToolWire::Responses, principal_of(&rig).await, inbound)
            .await
            .unwrap()
        else {
            panic!("the loop was not streamed");
        };
        assert_eq!(response["object"], "response");
        assert_eq!(response["status"], "completed");
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[test]
fn responses_input_becomes_chat_messages_and_back_as_function_items() {
    use litellm_app::inference::ResponsesEndpoint;
    use litellm_app::mcp::round::LoopWire;
    let body = json!({
        "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "hi" }] },
            { "type": "function_call", "call_id": "c1", "name": "srv-search", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "c1", "output": "found" },
        ],
    });
    let messages =
        ResponsesEndpoint::messages_of(body.as_object().unwrap()).expect("supported items");
    assert_eq!(messages[0], json!({ "role": "user", "content": "hi" }));
    assert_eq!(messages[1]["tool_calls"][0]["id"], "c1");
    assert_eq!(
        messages[2],
        json!({ "role": "tool", "tool_call_id": "c1", "content": "found" })
    );
    let mut round = serde_json::Map::new();
    let tool = json!({
        "type": "function",
        "function": { "name": "srv-search", "description": "d", "parameters": { "type": "object" } },
    });
    ResponsesEndpoint::shape(&mut round, &messages, &[tool]);
    assert_eq!(round["store"], false, "a round is not a stored response");
    assert_eq!(round["input"][1]["type"], "function_call");
    assert_eq!(round["input"][2]["type"], "function_call_output");
    assert_eq!(round["tools"][0]["name"], "srv-search");
    assert!(round["tools"][0].get("function").is_none());
}

#[test]
fn a_responses_input_item_the_loop_cannot_carry_is_refused() {
    use litellm_app::inference::ResponsesEndpoint;
    use litellm_app::mcp::round::LoopWire;
    let body = json!({ "input": [{ "type": "reasoning", "summary": [] }] });
    assert!(ResponsesEndpoint::messages_of(body.as_object().unwrap()).is_err());
}

#[test]
fn a_responses_answer_becomes_an_assistant_message_with_tool_calls() {
    use litellm_app::inference::ResponsesEndpoint;
    use litellm_app::mcp::round::LoopWire;
    let reply = ResponsesEndpoint::reply_of(&json!({
        "output": [
            { "type": "message", "content": [{ "type": "output_text", "text": "calling" }] },
            { "type": "function_call", "call_id": "c9", "name": "srv-search", "arguments": "{}" },
        ],
        "usage": { "input_tokens": 7, "output_tokens": 3 },
    }))
    .unwrap();
    assert_eq!(reply.message["content"], "calling");
    assert_eq!(reply.message["tool_calls"][0]["id"], "c9");
    assert_eq!(reply.usage.prompt_tokens, 7);
    assert_eq!(reply.usage.completion_tokens, 3);
}

/// The named SSE events of a streamed Responses loop, as `(event name, data)` in order.
async fn named_events(reply: ToolLoopReply) -> Vec<(String, Value)> {
    let ToolLoopReply::Stream(frames) = reply else {
        panic!("the loop was streamed");
    };
    frames
        .collect::<Vec<_>>()
        .await
        .iter()
        .filter_map(|frame| {
            let text = std::str::from_utf8(frame).ok()?;
            let mut name = None;
            let mut data = None;
            for line in text.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    name = Some(value.to_owned());
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data = serde_json::from_str::<Value>(value).ok();
                }
            }
            Some((name?, data?))
        })
        .collect()
}

async fn responses_stream(rig: &Rig) -> Vec<(String, Value)> {
    rig.stub
        .answers
        .lock()
        .unwrap()
        .push_back(calling_message(&["c1"]));
    let body = json!({
        "model": "chat",
        "input": "hello",
        "stream": true,
        "tools": [{ "type": "mcp", "server_url": "litellm_proxy", "require_approval": "never" }],
    });
    let mcp = ScriptedMcp::new("secret-result");
    let reply = service(rig, &mcp)
        .serve(
            ToolWire::Responses,
            principal_of(rig).await,
            rig.inbound(body, &[]),
        )
        .await
        .unwrap();
    named_events(reply).await
}

#[tokio::test]
async fn a_streamed_responses_loop_emits_tool_events_then_output_items_and_completion() {
    bounded(async {
        let rig = stocked("mcp_loop_responses_stream", Setup::default()).await;
        let events = responses_stream(&rig).await;
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names.first().copied(),
            Some("litellm.tool_call"),
            "{names:?}"
        );
        let result = names
            .iter()
            .position(|name| *name == "litellm.tool_result")
            .expect("the tool result event");
        let item = names
            .iter()
            .position(|name| *name == "response.output_item.done")
            .expect("the final output item");
        assert!(
            result < item,
            "tool events come before the answer: {names:?}"
        );
        assert_eq!(names.last().copied(), Some("response.completed"));
        assert_eq!(events[result].1["content"], "secret-result");
        assert_eq!(events[result].1["withheld"], false);
        let (_, completed) = events.last().unwrap();
        assert_eq!(completed["response"]["status"], "completed");
        assert_eq!(completed["response"]["object"], "response");
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn streamed_responses_tool_events_are_withheld_when_a_guardrail_is_bound() {
    bounded(async {
        let mut rig = stocked("mcp_loop_responses_stream_bound", Setup::default()).await;
        guard_key(&mut rig).await;
        let events = responses_stream(&rig).await;
        let tool_events: Vec<&Value> = events
            .iter()
            .filter(|(name, _)| name.starts_with("litellm.tool_"))
            .map(|(_, data)| data)
            .collect();
        assert_eq!(tool_events.len(), 2, "{events:?}");
        for data in tool_events {
            assert_eq!(data["withheld"], true);
        }
        let text = format!("{events:?}");
        assert!(!text.contains("secret-result"), "the tool result leaked");
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

/// A Responses loop request that calls one tool and then answers; `extra` sets `store`,
/// `previous_response_id` and the like.
fn stored_loop_body(input: &str, extra: Value) -> Value {
    let mut body = json!({
        "model": "chat",
        "input": input,
        "tools": [{ "type": "mcp", "server_url": "litellm_proxy", "require_approval": "never" }],
    });
    if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        body.extend(extra.clone());
    }
    body
}

async fn serve_responses_loop(
    rig: &Rig,
    principal: Arc<Principal>,
    inbound: litellm_app::inference::Inbound,
) -> Result<ToolLoopReply, litellm_app::error::AppError> {
    rig.stub
        .answers
        .lock()
        .unwrap()
        .push_back(calling_message(&["c1"]));
    service(rig, &ScriptedMcp::new("found"))
        .serve(ToolWire::Responses, principal, inbound)
        .await
}

async fn stored_answer(rig: &Rig, body: Value) -> Value {
    let reply = serve_responses_loop(rig, principal_of(rig).await, rig.inbound(body, &[]))
        .await
        .unwrap();
    let ToolLoopReply::Complete(response) = reply else {
        panic!("the loop was not streamed");
    };
    response
}

fn response_id(response: &Value) -> litellm_domain::ids::ResponseId {
    response["id"]
        .as_str()
        .and_then(|id| id.parse().ok())
        .expect("the answer carries a gateway response id")
}

#[tokio::test]
async fn a_responses_loop_with_store_true_saves_its_final_answer_for_the_caller_and_no_round() {
    bounded(async {
        let rig = stocked("mcp_loop_store_true", Setup::default()).await;
        let response =
            stored_answer(&rig, stored_loop_body("hello", json!({ "store": true }))).await;
        assert_eq!(response["store"], true);
        let id = response_id(&response);
        let saved = crate::app::responses::row(&rig, &id)
            .await
            .expect("the final answer is stored");
        assert_eq!(
            saved.status,
            litellm_domain::state::response::ResponseState::Completed
        );
        assert_eq!(saved.owner.team, rig.stack.fx.team);
        assert_eq!(saved.owner.user, Some(rig.stack.fx.owner));
        assert_eq!(saved.key, rig.stack.key.key);
        assert_eq!(saved.previous_response, None);
        assert_eq!(saved.depth, 0);
        assert_eq!(saved.input_snapshot.len(), 1, "the client's input item");
        assert!(!saved.output_items.is_empty());
        assert_eq!(
            crate::app::responses::count_rows(&rig).await,
            1,
            "the two rounds are steps, not stored responses"
        );
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2);
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_responses_loop_with_store_false_saves_nothing() {
    bounded(async {
        let rig = stocked("mcp_loop_store_false", Setup::default()).await;
        let response =
            stored_answer(&rig, stored_loop_body("hello", json!({ "store": false }))).await;
        assert_eq!(response["store"], false);
        assert!(response["id"].as_str().unwrap().starts_with("resp_"));
        assert_eq!(crate::app::responses::count_rows(&rig).await, 0);
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_responses_loop_continues_from_previous_response_id_and_saves_the_chain() {
    bounded(async {
        let rig = stocked("mcp_loop_continue", Setup::default()).await;
        let first = stored_answer(&rig, stored_loop_body("hello", json!({}))).await;
        let first_id = response_id(&first);
        let parent = crate::app::responses::row(&rig, &first_id).await.unwrap();
        let second = stored_answer(
            &rig,
            stored_loop_body(
                "and then?",
                json!({ "previous_response_id": first_id.to_string() }),
            ),
        )
        .await;
        assert_eq!(second["previous_response_id"], first_id.to_string());
        let child = crate::app::responses::row(&rig, &response_id(&second))
            .await
            .expect("the continuation is stored");
        assert_eq!(child.previous_response, Some(first_id));
        assert_eq!(child.depth, 1);
        assert_eq!(
            child.input_snapshot.len(),
            parent.input_snapshot.len() + parent.output_items.len() + 1,
            "the parent's history and the new input item"
        );
        assert_eq!(crate::app::responses::count_rows(&rig).await, 2);
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_responses_loop_that_continues_an_unknown_response_is_refused_before_any_round() {
    bounded(async {
        let rig = stocked("mcp_loop_unknown_parent", Setup::default()).await;
        let unknown = litellm_domain::ids::ResponseId::from_ulid(Ulid::new());
        let body = stored_loop_body(
            "hello",
            json!({ "previous_response_id": unknown.to_string() }),
        );
        let refused =
            serve_responses_loop(&rig, principal_of(&rig).await, rig.inbound(body, &[])).await;
        assert!(matches!(
            refused.err(),
            Some(litellm_app::error::AppError::Admission(
                litellm_app::admission::AdmissionFailure::PreviousResponseNotFound
            ))
        ));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_responses_loop_cannot_continue_an_answer_another_member_owns() {
    bounded(async {
        let rig = stocked("mcp_loop_foreign_parent", Setup::default()).await;
        let first = stored_answer(&rig, stored_loop_body("hello", json!({}))).await;
        let colleague = crate::app::responses::member_key(&rig, "colleague@example.test").await;
        let body = stored_loop_body("and then?", json!({ "previous_response_id": first["id"] }));
        let mut inbound = rig.inbound(body, &[]);
        inbound.creds = Some(litellm_app::auth::Credentials::Bearer(colleague));
        let principal = rig
            .services()
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await
            .unwrap();
        let calls = rig.stub.calls.load(Ordering::SeqCst);
        let refused = serve_responses_loop(&rig, principal, inbound).await;
        assert!(matches!(
            refused.err(),
            Some(litellm_app::error::AppError::Admission(
                litellm_app::admission::AdmissionFailure::PreviousResponseNotFound
            ))
        ));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), calls);
        assert_eq!(crate::app::responses::count_rows(&rig).await, 1);
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_streamed_responses_loop_saves_its_answer_before_the_completion_frame() {
    bounded(async {
        let rig = stocked("mcp_loop_store_stream", Setup::default()).await;
        let events = responses_stream(&rig).await;
        let (name, completed) = events.last().unwrap();
        assert_eq!(name, "response.completed");
        let id = response_id(&completed["response"]);
        assert!(crate::app::responses::row(&rig, &id).await.is_some());
        assert_eq!(crate::app::responses::count_rows(&rig).await, 1);
        drained(&rig).await;
        rig.close().await;
    })
    .await;
}
