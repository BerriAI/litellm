//! What a browser and an MCP client see of the authorization server: the pages carry a content
//! security policy and escape every dynamic value, and a client that starts with nothing but the
//! MCP URL discovers the authorization server, registers, authorizes, gets a token and calls
//! tools, over real sockets (design §8.10.12, RFC 9728, RFC 8414, RFC 7591, RFC 7636).

use std::collections::HashSet;
use std::sync::Mutex;

use futures_util::future::BoxFuture;
use litellm_api_http::mcp::router as mcp_router;
use litellm_app::auth::{ApiCredentials, Credentials, Selected};
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::call::ToolCallRequest;
use litellm_app::mcp::catalog::ItemPage;
use litellm_app::mcp::session::{
    ListedTools, McpAccessError, McpAdmission, McpFlowError, McpFlows, ToolReply,
};
use litellm_app::oauth::grants::GatewayAdmission;
use litellm_test_suite::mcp_client::{McpSession, McpTestClient, Opened, Transport};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use tokio_util::sync::CancellationToken;
use tower::layer::util::Identity;

use super::*;
use crate::app::oauth::admission::admission_over;
use crate::http_mcp::{HOST, StubFlows, config as mcp_config};

const PAGE_POLICY: &str = "default-src 'none'; form-action 'self'; style-src 'unsafe-inline'";

/// The page policy allows no script, no framing, no outside connection, and forms only to this
/// origin; it is on every page and the pages are never cached.
fn assert_page_headers(reply: &Reply, what: &str) {
    let policy = reply
        .headers
        .get("content-security-policy")
        .unwrap_or_else(|| panic!("{what}: no content security policy"))
        .to_str()
        .unwrap();
    assert_eq!(policy, PAGE_POLICY, "{what}");
    for loosened in ["script-src", "unsafe-eval", "frame-ancestors *", "*"] {
        assert!(
            !policy.contains(loosened),
            "{what}: `{loosened}` in {policy}"
        );
    }
    assert_eq!(
        reply.headers.get(CACHE_CONTROL).unwrap(),
        "no-store",
        "{what}"
    );
}

#[tokio::test]
async fn consent_and_connect_pages_escape_all_dynamic_values_and_set_csp() {
    let user = UserId::new(Ulid::new());
    let (app, _) = app_over_teams(
        rig(),
        BASE,
        100,
        &[],
        LoggedIn(user),
        None,
        vec![team("<b>one</b>"), team("\"two\" & <i>")],
    );
    let hostile = "<script>alert(1)</script>";
    let registered = call(
        &app,
        "POST",
        "/register",
        PEER,
        &[],
        Some((
            "application/json",
            json!({"redirect_uris": [REDIRECT], "client_name": hostile}).to_string(),
        )),
    )
    .await;
    assert_eq!(
        registered.status,
        StatusCode::CREATED,
        "{}",
        registered.body
    );
    let client = registered.body["client_id"].as_str().unwrap().to_owned();

    let started = call(
        &app,
        "GET",
        &authorize_path("/authorize", &client),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    let cookie = flow_cookie_header(&started);
    let connect = call(
        &app,
        "GET",
        "/authorize/flow",
        PEER,
        &[("cookie", cookie.as_str())],
        None,
    )
    .await;
    assert_eq!(connect.status, StatusCode::OK);
    assert_page_headers(&connect, "the connection page");
    let html = String::from_utf8_lossy(&connect.raw).into_owned();
    assert!(!html.contains("<script"), "{html}");
    assert!(
        !html.contains("<b>one</b>") && !html.contains("<i>"),
        "{html}"
    );
    for escaped in [
        "&lt;script&gt;alert(1)&lt;/script&gt;",
        "&lt;b&gt;one&lt;/b&gt;",
        "&quot;two&quot; &amp; &lt;i&gt;",
    ] {
        assert!(html.contains(escaped), "`{escaped}` missing from {html}");
    }

    // Every other page the routes render carries the same policy: the sign in again page, the
    // error page of an unusable client and the device code entry.
    let blind = call(&app, "GET", "/authorize/flow", PEER, &[SESSION], None).await;
    assert_eq!(blind.status, StatusCode::FORBIDDEN);
    assert_page_headers(&blind, "the sign in again page");
    let unknown_client = call(
        &app,
        "GET",
        &authorize_path("/authorize", &Ulid::new().to_string()),
        PEER,
        &[SESSION],
        None,
    )
    .await;
    assert_ne!(unknown_client.status, StatusCode::SEE_OTHER);
    assert!(unknown_client.headers.get("location").is_none());
    assert_page_headers(&unknown_client, "the error page");
    let device = call(&app, "GET", "/authorize/device", PEER, &[SESSION], None).await;
    assert_eq!(device.status, StatusCode::OK);
    assert_page_headers(&device, "the device code page");
}

/// The MCP use cases of the stub, behind the admission of the gateway's own access tokens: a
/// request is served only when the token of the real authorization server is accepted, and it
/// is then the user and the team of the grant who are served.
struct TokenFlows {
    stub: Arc<StubFlows>,
    admission: GatewayAdmission<crate::app::oauth::support::MemGrants>,
    served: Mutex<Vec<(UserId, Option<TeamId>, Option<String>)>>,
}

impl McpFlows for TokenFlows {
    fn authenticate<'a>(
        &'a self,
        creds: ApiCredentials,
        ctx: &'a RequestContext,
        scope: &'a RouteScope,
        headers: &'a HeaderMap,
    ) -> BoxFuture<'a, Result<McpPrincipal, McpAccessError>> {
        Box::pin(async move {
            let admitted = self.admission.admit(&creds, scope).await?;
            let granted = admitted.granted.ok_or(AuthError::Unauthenticated)?;
            let Selected::User { user, team, .. } = granted.selection.entity else {
                return Err(AuthError::Forbidden.into());
            };
            self.served
                .lock()
                .unwrap()
                .push((user, team, granted.client_id));
            let stand_in = ApiCredentials {
                gateway: Some(Credentials::Bearer(SecretValue::new("good-oauth-user"))),
                upstream: None,
                consumed: HashSet::new(),
            };
            self.stub.authenticate(stand_in, ctx, scope, headers).await
        })
    }

    fn list_tools<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ListedTools, McpFlowError>> {
        self.stub.list_tools(principal, scope, cursor)
    }

    fn list_prompts<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        self.stub.list_prompts(principal, scope, cursor)
    }

    fn list_resources<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        self.stub.list_resources(principal, scope, cursor)
    }

    fn list_resource_templates<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        cursor: Option<&'a str>,
    ) -> BoxFuture<'a, Result<ItemPage, McpFlowError>> {
        self.stub.list_resource_templates(principal, scope, cursor)
    }

    fn call_tool<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        scope: &'a RouteScope,
        request: ToolCallRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<ToolReply, McpFlowError>> {
        self.stub.call_tool(principal, scope, request, cancel)
    }
}

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
}

/// The value of a quoted parameter of a `WWW-Authenticate` challenge.
fn challenge_parameter(challenge: &str, name: &str) -> String {
    let start = challenge
        .find(&format!("{name}=\""))
        .unwrap_or_else(|| panic!("`{name}` is not in `{challenge}`"))
        + name.len()
        + 2;
    let end = challenge[start..].find('"').unwrap() + start;
    challenge[start..end].to_owned()
}

fn encoded(value: &str) -> String {
    url::form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_client_discovers_authorizes_and_calls_tools_end_to_end() {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let user = UserId::new(Ulid::new());
    let chosen = team("platform");
    let (oauth, rig) = app_over_teams(
        rig(),
        &base,
        100,
        &[],
        LoggedIn(user),
        None,
        vec![chosen.clone()],
    );
    let flows = Arc::new(TokenFlows {
        stub: StubFlows::new(),
        admission: admission_over(&rig, config(&base)),
        served: Mutex::new(Vec::new()),
    });
    let mut config = mcp_config();
    config.public_base_url = Some(base.clone());
    let mcp = mcp_router(
        Arc::clone(&flows),
        Arc::new(LocalSessionManager::default()),
        Identity::new(),
        config,
    );
    let app = oauth
        .merge(mcp)
        .into_make_service_with_connect_info::<SocketAddr>();
    let server = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("end to end gateway stopped: {error}");
        }
    });
    let http = http_client();
    let anonymous = || McpTestClient::new(&base).unwrap().with_host(HOST);

    // 1. Nothing but the MCP URL: the refusal names where the protected resource is described.
    let refused = anonymous()
        .send(
            "POST",
            "/mcp",
            &[],
            Some(&litellm_test_suite::mcp_client::initialize_body(
                "2025-06-18",
                json!({}),
            )),
        )
        .await
        .unwrap();
    assert_eq!(refused.status, 401, "{}", refused.body);
    let metadata_url = challenge_parameter(
        refused.header("www-authenticate").expect("a challenge"),
        "resource_metadata",
    );

    // 2. The protected resource names its authorization server, which describes its endpoints.
    let resource: Value = http
        .get(&metadata_url)
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .map(|body| serde_json::from_slice::<Value>(&body).unwrap())
        .unwrap();
    assert_eq!(resource["resource"], format!("{base}/mcp"));
    let issuer = resource["authorization_servers"][0]
        .as_str()
        .unwrap()
        .to_owned();
    let server_metadata: Value = http
        .get(format!("{issuer}/.well-known/oauth-authorization-server"))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .map(|body| serde_json::from_slice::<Value>(&body).unwrap())
        .unwrap();
    assert_eq!(server_metadata["issuer"], issuer);
    assert_eq!(
        server_metadata["code_challenge_methods_supported"],
        json!(["S256"])
    );
    let endpoint = |name: &str| server_metadata[name].as_str().unwrap().to_owned();

    // 3. Dynamic registration of a public client.
    let registered: Value = http
        .post(endpoint("registration_endpoint"))
        .header("content-type", "application/json")
        .body(json!({"redirect_uris": [REDIRECT], "client_name": "End To End Client"}).to_string())
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .map(|body| serde_json::from_slice::<Value>(&body).unwrap())
        .unwrap();
    let client = registered["client_id"].as_str().unwrap().to_owned();

    // 4. The browser step: authorize, land on the connection page, complete.
    let challenge = litellm_domain::oauth::pkce::challenge_s256(CLIENT_VERIFIER);
    let authorize = format!(
        "{}?response_type=code&client_id={client}&redirect_uri={}&state=e2e-state&code_challenge={challenge}&code_challenge_method=S256&scope=mcp&resource={}",
        endpoint("authorization_endpoint"),
        encoded(REDIRECT),
        encoded(&resource["resource"].as_str().unwrap().to_owned()),
    );
    let started = http
        .get(&authorize)
        .header("cookie", "litellm_session=s1")
        .send()
        .await
        .unwrap();
    assert_eq!(started.status(), 303);
    assert_eq!(started.headers()["location"], "/authorize/flow");
    let flow_cookie = started
        .headers()
        .get_all("set-cookie")
        .iter()
        .map(|value| value.to_str().unwrap())
        .find(|value| value.starts_with(FLOW_COOKIE_NAME))
        .expect("the flow cookie")
        .split(';')
        .next()
        .unwrap()
        .to_owned();
    let browser = format!("litellm_session=s1; {flow_cookie}");
    let page = http
        .get(format!("{base}/authorize/flow"))
        .header("cookie", &browser)
        .send()
        .await
        .unwrap();
    assert_eq!(page.status(), 200);
    assert!(page.headers().contains_key("content-security-policy"));
    let done = http
        .post(format!("{base}/authorize/complete"))
        .header("cookie", &browser)
        .header("content-type", "application/x-www-form-urlencoded")
        .body("csrf=c")
        .send()
        .await
        .unwrap();
    assert_eq!(done.status(), 303);
    let back = Url::parse(done.headers()["location"].to_str().unwrap()).unwrap();
    assert_eq!(back.host_str(), Some("127.0.0.1"));
    assert_eq!(query(&back, "state").as_deref(), Some("e2e-state"));
    assert_eq!(query(&back, "iss").as_deref(), Some(issuer.as_str()));
    let code = query(&back, "code").unwrap();

    // 5. The token endpoint: the code and the verifier give an access token and a refresh token.
    let tokens: Value = http
        .post(endpoint("token_endpoint"))
        .header("content-type", "application/x-www-form-urlencoded")
        .body(format!(
            "grant_type=authorization_code&client_id={client}&code={code}&redirect_uri={}&code_verifier={CLIENT_VERIFIER}",
            encoded(REDIRECT)
        ))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .map(|body| serde_json::from_slice::<Value>(&body).unwrap())
        .unwrap();
    let access = tokens["access_token"].as_str().unwrap().to_owned();
    let refresh = tokens["refresh_token"].as_str().unwrap().to_owned();
    assert_eq!(
        tokens["token_type"]
            .as_str()
            .map(str::to_lowercase)
            .as_deref(),
        Some("bearer")
    );

    // 6. The tools of the gateway, with the token.
    let opened = McpSession::open(
        anonymous().with_token(&access),
        Transport::StatefulStreamable,
        "2025-06-18",
        "/mcp",
        json!({}),
    )
    .await
    .unwrap();
    let mut session = match opened {
        Opened::Ready(session) => session,
        Opened::Refused(reply) => panic!(
            "a client with the access token was refused: {} {}",
            reply.status, reply.body
        ),
    };
    let listed = session.rpc("tools/list", json!({})).await.unwrap();
    assert_eq!(listed["result"]["tools"][0]["name"], "echo", "{listed}");
    let called = session
        .rpc(
            "tools/call",
            json!({"name": "echo", "arguments": {"text": "from the oauth client"}}),
        )
        .await
        .unwrap();
    assert_eq!(
        called["result"]["content"][0]["text"], "from the oauth client",
        "{called}"
    );
    let served = flows.served.lock().unwrap().clone();
    assert!(!served.is_empty());
    for (served_user, served_team, served_client) in served {
        assert_eq!(served_user, user);
        assert_eq!(served_team, Some(chosen.id));
        assert_eq!(served_client.as_deref(), Some(client.as_str()));
    }

    // 7. What is not an access token of this gateway reaches nothing: a made up token, and the
    // refresh token (an opaque value that is no JWT).
    for bearer in ["not-a-token", refresh.as_str()] {
        let refused = anonymous()
            .with_token(bearer)
            .send(
                "POST",
                "/mcp",
                &[],
                Some(&litellm_test_suite::mcp_client::rpc_body(
                    1,
                    "tools/list",
                    json!({}),
                )),
            )
            .await
            .unwrap();
        assert_eq!(refused.status, 401, "`{bearer}`: {}", refused.body);
    }

    // 8. Revoking the grant ends the access token's use at once.
    let revoked = http
        .post(format!("{base}/revoke"))
        .header("content-type", "application/x-www-form-urlencoded")
        .body(format!("token={refresh}"))
        .send()
        .await
        .unwrap();
    assert_eq!(revoked.status(), 200);
    let after = anonymous()
        .with_token(&access)
        .send(
            "POST",
            "/mcp",
            &[],
            Some(&litellm_test_suite::mcp_client::rpc_body(
                2,
                "tools/list",
                json!({}),
            )),
        )
        .await
        .unwrap();
    assert_eq!(after.status, 401, "{}", after.body);
    server.abort();
}
