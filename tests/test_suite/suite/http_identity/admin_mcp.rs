//! The hosted admin MCP server, `POST /admin/v1/mcp` (design §8.17.4, ruling 53; Python
//! `admin_mcp.py`): license first, a credential header only (never the session cookie), the
//! management operations as tools, and every tool call an in-process request to the route itself,
//! which authorizes and audits it as a direct request.

use std::sync::Arc;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::admin_mcp::AdminMcpConfig;
use litellm_api_http::mcp::{HostOriginPolicy, ProtocolPolicy};
use litellm_domain::authz::Role;
use litellm_domain::oauth::scope::OAuthScope;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::admin_identity::AdminRig;
use super::{Req, body_json};

const URI: &str = "/admin/v1/mcp";
const HOST: &str = "gateway.test";
const CREATE_ORG: &str = "post_admin_v1_organizations";

/// Mounts the hosted server over the rig's management routes with a configuration.
pub(super) type Mount = Arc<dyn Fn(AdminMcpConfig) -> Result<Router, String> + Send + Sync>;

/// The configuration of the rig: the whole catalog, writes included.
pub(super) fn config() -> AdminMcpConfig {
    AdminMcpConfig {
        read_only: false,
        allowed_tools: Vec::new(),
        max_result_bytes: 1 << 20,
        host_origin: HostOriginPolicy {
            allowed_hosts: vec![HOST.to_owned()],
            allowed_origins: Vec::new(),
        },
        protocol: ProtocolPolicy::default(),
        max_message_bytes: 64 * 1024,
        shutdown: CancellationToken::new(),
    }
}

fn rpc(method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
}

fn call(tool: &str, arguments: Value) -> Value {
    rpc("tools/call", json!({"name": tool, "arguments": arguments}))
}

fn mcp(credential: Option<&str>, body: &Value) -> Req {
    let mut req = Req::post(URI)
        .header("host", HOST)
        .header("accept", "application/json, text/event-stream");
    if let Some(credential) = credential {
        req = req.header("authorization", &format!("Bearer {credential}"));
    }
    req.json(body)
}

async fn master(app: &Router, body: &Value) -> (StatusCode, Value) {
    let resp = mcp(Some(super::admin_identity::MASTER), body)
        .send(app)
        .await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn licensed(case: &str) -> AdminRig {
    let rig = AdminRig::new(case).await;
    rig.bootstrap().await;
    rig.base.grant(&["admin_mcp"]).await;
    rig
}

/// The audit rows other than the master key's own `master_key.break_glass` row, which every
/// authentication with the master key writes (the MCP route's and the route a tool call reaches).
async fn audit_rows(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action <> 'master_key.break_glass'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

fn tool_names(listed: &Value) -> Vec<String> {
    listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn an_unlicensed_gateway_refuses_before_authentication() {
    let rig = AdminRig::new("admin_mcp_unlicensed").await;
    rig.bootstrap().await;
    for credential in [None, Some(super::admin_identity::MASTER)] {
        let resp = mcp(credential, &rpc("tools/list", json!({})))
            .send(&rig.app)
            .await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            body_json(resp).await,
            json!({"error": "license_required", "feature_id": "admin_mcp", "mount": URI})
        );
    }
}

#[tokio::test]
async fn only_a_credential_header_is_accepted_never_the_session_cookie() {
    let rig = licensed("admin_mcp_credentials").await;
    let before = audit_rows(&rig).await;
    let none = mcp(None, &rpc("tools/list", json!({})))
        .send(&rig.app)
        .await;
    assert_eq!(none.status(), StatusCode::UNAUTHORIZED);
    // A signed-in platform administrator's browser: cookie and CSRF token, no credential header.
    let admin = rig.admin_browser().await;
    let cookie = admin
        .write(Method::POST, URI)
        .header("host", HOST)
        .header("accept", "application/json, text/event-stream")
        .json(&call(CREATE_ORG, json!({"body": {"name": "cookie-org"}})))
        .send(&rig.app)
        .await;
    assert_eq!(cookie.status(), StatusCode::UNAUTHORIZED);
    let wrong = mcp(
        Some("not-the-master-key-0000000000000000"),
        &rpc("tools/list", json!({})),
    )
    .send(&rig.app)
    .await;
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(audit_rows(&rig).await, before, "nothing was written");
    // Host and protocol version follow the `[mcp]` policy.
    let foreign_host = Req::post(URI)
        .header("host", "attacker.test")
        .header(
            "authorization",
            &format!("Bearer {}", super::admin_identity::MASTER),
        )
        .json(&rpc("tools/list", json!({})))
        .send(&rig.app)
        .await;
    assert_eq!(foreign_host.status(), StatusCode::FORBIDDEN);
    let old_version = mcp(
        Some(super::admin_identity::MASTER),
        &rpc("tools/list", json!({})),
    )
    .header("mcp-protocol-version", "1999-01-01")
    .send(&rig.app)
    .await;
    assert_eq!(old_version.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn the_tools_are_the_management_operations_and_not_the_server_itself() {
    let rig = licensed("admin_mcp_catalog").await;
    let (status, listed) = master(&rig.app, &rpc("tools/list", json!({}))).await;
    assert_eq!(status, StatusCode::OK, "{listed}");
    let names = tool_names(&listed);
    assert!(names.contains(&CREATE_ORG.to_owned()), "{names:?}");
    assert!(names.contains(&"get_admin_v1_organizations".to_owned()));
    assert!(!names.contains(&"post_admin_v1_mcp".to_owned()));
    assert!(
        names.iter().all(|name| !name.contains("_ui_v1_")),
        "{names:?}"
    );
    let tool = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == CREATE_ORG)
        .unwrap();
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));
    assert!(tool["inputSchema"]["properties"]["body"].is_object());
    assert!(
        tool["description"]
            .as_str()
            .unwrap()
            .ends_with("(POST /admin/v1/organizations)")
    );
}

#[tokio::test]
async fn a_write_tool_runs_the_route_and_writes_its_audit_row() {
    let rig = licensed("admin_mcp_write").await;
    let before = audit_rows(&rig).await;
    let (status, reply) = master(
        &rig.app,
        &call(CREATE_ORG, json!({"body": {"name": "mcp-org"}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let result = &reply["result"];
    assert_eq!(result["isError"], json!(false), "{reply}");
    assert_eq!(result["structuredContent"]["status"], 201);
    let id = result["structuredContent"]["body"]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(
        audit_rows(&rig).await,
        before + 1,
        "the route's own audit row"
    );
    // A read tool with a path parameter reaches the row the write made.
    let (_, read) = master(
        &rig.app,
        &call("get_admin_v1_organizations_id", json!({"path": {"id": id}})),
    )
    .await;
    assert_eq!(read["result"]["structuredContent"]["status"], 200, "{read}");
    assert_eq!(
        read["result"]["structuredContent"]["body"]["name"],
        "mcp-org"
    );
    assert_eq!(audit_rows(&rig).await, before + 1);
}

#[tokio::test]
async fn a_caller_the_route_refuses_gets_an_error_result_and_nothing_is_written() {
    let rig = licensed("admin_mcp_forbidden").await;
    let viewer =
        super::admin_gateway_tokens::member(&rig, "mcp-viewer@example.test", Role::Viewer).await;
    let token = super::admin_gateway_tokens::cli_token(
        &rig,
        viewer,
        &[OAuthScope::AdminRead, OAuthScope::AdminWrite],
    )
    .await;
    let before = audit_rows(&rig).await;
    let resp = mcp(
        Some(token.secret.expose()),
        &call(CREATE_ORG, json!({"body": {"name": "viewer-org"}})),
    )
    .send(&rig.app)
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let reply = body_json(resp).await;
    assert_eq!(reply["result"]["isError"], json!(true), "{reply}");
    assert_eq!(reply["result"]["structuredContent"]["status"], 403);
    assert_eq!(audit_rows(&rig).await, before);
}

#[tokio::test]
async fn unknown_tools_and_malformed_arguments_are_invalid_params_and_send_nothing() {
    let rig = licensed("admin_mcp_invalid").await;
    let before = audit_rows(&rig).await;
    for body in [
        call("post_admin_v1_unknown", json!({})),
        call("get_admin_v1_organizations_id", json!({})),
        call("get_admin_v1_organizations_id", json!({"path": {"id": ""}})),
        call(
            "get_admin_v1_organizations_id",
            json!({"path": {"id": "a", "other": "b"}}),
        ),
        call(
            CREATE_ORG,
            json!({"body": {"name": "x"}, "headers": {"cookie": "c"}}),
        ),
        call("get_admin_v1_organizations", json!({"body": {"name": "x"}})),
        call("get_admin_v1_organizations", json!({"query": "limit=1"})),
        call(
            "get_admin_v1_organizations",
            json!({"query": {"limit": {"n": 1}}}),
        ),
    ] {
        let (status, reply) = master(&rig.app, &body).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(reply["error"]["code"], -32602, "{body}: {reply}");
    }
    assert_eq!(audit_rows(&rig).await, before);
}

#[tokio::test]
async fn read_only_and_allowed_tools_narrow_the_catalog_and_refuse_the_rest() {
    let rig = licensed("admin_mcp_narrowed").await;
    let read_only = (rig.admin_mcp)(AdminMcpConfig {
        read_only: true,
        ..config()
    })
    .unwrap();
    let (_, listed) = master(&read_only, &rpc("tools/list", json!({}))).await;
    // A tool is named by its operation's `operationId`, so the method is read from the
    // description, which ends with `(METHOD /path)`.
    let tools = listed["result"]["tools"].as_array().unwrap();
    assert!(!tools.is_empty());
    for tool in tools {
        let description = tool["description"].as_str().unwrap();
        assert!(description.contains("(GET /admin/"), "{tool}");
    }
    assert!(!tool_names(&listed).contains(&CREATE_ORG.to_owned()));
    let before = audit_rows(&rig).await;
    let (_, refused) = master(
        &read_only,
        &call(CREATE_ORG, json!({"body": {"name": "read-only-org"}})),
    )
    .await;
    assert_eq!(refused["error"]["code"], -32602, "{refused}");
    assert_eq!(audit_rows(&rig).await, before);

    let allowed = (rig.admin_mcp)(AdminMcpConfig {
        allowed_tools: vec!["get_admin_v1_organizations".to_owned()],
        ..config()
    })
    .unwrap();
    let (_, listed) = master(&allowed, &rpc("tools/list", json!({}))).await;
    assert_eq!(tool_names(&listed), ["get_admin_v1_organizations"]);

    let unknown = (rig.admin_mcp)(AdminMcpConfig {
        allowed_tools: vec!["get_admin_v1_no_such_route".to_owned()],
        ..config()
    });
    assert!(unknown.is_err(), "an unknown allowed tool stops the mount");
}

#[tokio::test]
async fn a_reply_past_the_result_limit_is_an_error_result_never_cut() {
    let rig = licensed("admin_mcp_result_limit").await;
    let small = (rig.admin_mcp)(AdminMcpConfig {
        max_result_bytes: 16,
        ..config()
    })
    .unwrap();
    let (_, reply) = master(&small, &call("get_admin_v1_organizations", json!({}))).await;
    assert_eq!(reply["result"]["isError"], json!(true), "{reply}");
    assert_eq!(reply["result"]["content"][0]["text"], "result_too_large");
}
