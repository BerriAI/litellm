//! The tool loop's model on the real call pipeline (plan P7 Task 37): rounds share one request id
//! and each is its own operation under `part_index = round`.

use std::sync::Arc;
use std::sync::atomic::Ordering;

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
};
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::ids::RequestId;
use litellm_infra_postgres::ids::to_uuid;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::Rig;
use crate::app::subcall::{drained, request, stocked};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

async fn principal_of(rig: &Rig) -> Arc<Principal> {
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

async fn parts_of(rig: &Rig, request_id: RequestId) -> Vec<i64> {
    sqlx::query_scalar!(
        r#"SELECT part_index AS "part_index!" FROM spend_events WHERE request_id = $1 ORDER BY part_index"#,
        to_uuid(request_id.ulid())
    )
    .fetch_all(rig.pg())
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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

/// An MCP side that records who the loop made of the caller and offers no tool.
#[derive(Default)]
struct RecordingMcp {
    seen: std::sync::Mutex<Option<(http::HeaderMap, std::collections::HashSet<http::HeaderName>)>>,
}

impl BridgeMcp for RecordingMcp {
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
        Box::pin(async { Ok(Vec::new()) })
    }

    fn call<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
        _request: ToolCallRequest,
        _cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolCallOutcome, McpCallError>> {
        Box::pin(async { Err(McpCallError::UnknownTool) })
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn gateway_credentials_and_cookies_are_consumed_and_never_forwardable_to_tool_servers() {
    bounded(async {
        let rig = stocked("mcp_loop_credentials", Setup::default()).await;
        let mut body = serde_json::to_value(request("chat")).unwrap();
        body["messages"] = json!(messages());
        body["tools"] = json!([{ "type": "mcp", "server_url": "litellm_proxy" }]);
        let inbound = rig.inbound(
            body,
            &[
                ("authorization", "Bearer gateway-secret"),
                ("x-litellm-api-key", "gateway-secret"),
                ("cookie", "session=abc"),
                ("x-tenant", "acme"),
            ],
        );
        let mcp = Arc::new(RecordingMcp::default());
        let service = Arc::new(ToolLoopService::new(
            rig.services(),
            Arc::clone(&mcp) as Arc<dyn BridgeMcp>,
            "https://gw.example.com".to_owned(),
            LoopConfig::default(),
        ));
        assert!(service.wants(&inbound.body));
        let reply = service.chat(inbound).await.unwrap();
        assert!(matches!(reply, ToolLoopReply::Complete(_)));
        let (headers, consumed) = mcp.seen.lock().unwrap().take().unwrap();
        for name in ["authorization", "x-litellm-api-key", "cookie"] {
            assert!(!headers.contains_key(name), "{name} must not be forwardable");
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
