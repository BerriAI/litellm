use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_domain::mcp::auth::{ClientAuthMethod, StaticScheme, UpstreamAuth};
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, ProtocolVersion, UpstreamTransport,
    Visibility,
};
use litellm_domain::mcp::variable::Resolved;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_mcp::{
    AuthBuildError, BackendLimits, BuiltAuth, ConnectorConfig, HeaderBuilder, HeaderSpec,
    InboundHeaders, McpUpstreamConnector, ResolvedSecret, SigV4Signer,
};
use litellm_ports::mcp::{
    CallContext, CallerScope, CredentialSource, RequestSigner, ResolvedCredential,
    UpstreamConnector,
};
use litellm_test_suite::mcp_fixture::{FakeMcpConfig, FakeMcpUpstream};
use litellm_util::secret::SecretValue;
use tokio_util::sync::CancellationToken;
use url::Url;

const GATEWAY_KEY: &str = "Bearer sk-gateway-virtual-key-1234";
const SUITE_ACCESS_KEY: &str = "AKIDEXAMPLE";
const SUITE_SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";

fn configured() -> Url {
    Url::parse("https://mcp.example.com/mcp").unwrap()
}

fn spec<'a>(
    auth: &'a UpstreamAuth,
    configured: &'a Url,
    statics: &'a BTreeMap<String, String>,
    forward: &'a [String],
    vars: &'a Resolved,
) -> HeaderSpec<'a> {
    HeaderSpec {
        auth,
        alias: Some("Docs"),
        configured,
        allow_caller_override: false,
        static_headers: statics,
        forward_headers: forward,
        variables: vars,
    }
}

fn inbound(pairs: &[(&str, &str)], consumed: &[&str]) -> InboundHeaders {
    let mut headers = HeaderMap::new();
    for (name, value) in pairs {
        headers.append(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    InboundHeaders {
        headers,
        consumed: consumed
            .iter()
            .map(|n| HeaderName::from_bytes(n.as_bytes()).unwrap())
            .collect::<HashSet<_>>(),
    }
}

fn value(s: &str) -> ResolvedSecret {
    ResolvedSecret::Value(SecretValue::new(s))
}

fn built(auth: &BuiltAuth) -> BTreeMap<String, String> {
    auth.headers
        .iter()
        .map(|(n, v)| (n.to_owned(), v.expose().to_owned()))
        .collect()
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

fn build(
    auth: &UpstreamAuth,
    secret: &ResolvedSecret,
    ctx: &InboundHeaders,
    forward: &[String],
) -> Result<BTreeMap<String, String>, AuthBuildError> {
    let url = configured();
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    HeaderBuilder::build(
        &spec(auth, &url, &statics, forward, &vars),
        secret,
        &url,
        ctx,
    )
    .map(|b| built(&b))
}

fn static_auth(scheme: StaticScheme, header_name: Option<&str>) -> UpstreamAuth {
    UpstreamAuth::Static {
        scheme,
        header_name: header_name.map(str::to_owned),
    }
}

fn suite_aws() -> Arc<AwsAuth> {
    Arc::new(
        AwsAuth::new(AwsAuthConfig {
            region: "us-east-1".to_owned(),
            static_keys: Some((
                SUITE_ACCESS_KEY.to_owned(),
                SecretValue::new(SUITE_SECRET_KEY),
                None,
            )),
            role_arn: None,
            external_id: None,
        })
        .unwrap(),
    )
}

#[test]
fn static_schemes_build_expected_headers() {
    let none = inbound(&[], &[]);
    let cases = [
        (StaticScheme::ApiKey, None, "x-api-key", "k-1"),
        (StaticScheme::Bearer, None, "authorization", "Bearer k-1"),
        (
            StaticScheme::Basic,
            None,
            "authorization",
            "Basic dXNlcjpwdw==",
        ),
        (StaticScheme::Authorization, None, "authorization", "k-1"),
        (StaticScheme::Token, None, "authorization", "Token k-1"),
        (
            StaticScheme::Bearer,
            Some("X-Upstream-Token"),
            "x-upstream-token",
            "Bearer k-1",
        ),
        (StaticScheme::ApiKey, Some("api-key"), "api-key", "k-1"),
    ];
    for (scheme, header_name, name, expected) in cases {
        let secret = if scheme == StaticScheme::Basic {
            "user:pw"
        } else {
            "k-1"
        };
        let out = build(
            &static_auth(scheme, header_name),
            &value(secret),
            &none,
            &[],
        )
        .unwrap();
        assert_eq!(
            out,
            BTreeMap::from([(name.to_owned(), expected.to_owned())]),
            "{scheme:?}"
        );
    }
}

#[test]
fn oauth_tokens_and_byok_keys_become_the_expected_headers() {
    let none = inbound(&[], &[]);
    let oauth = UpstreamAuth::Oauth2ClientCredentials {
        token_url: Url::parse("https://idp.example.com/token").unwrap(),
        scopes: Vec::new(),
        audience: None,
        resource: None,
        token_endpoint_auth: ClientAuthMethod::None,
        client_id: None,
    };
    let out = build(&oauth, &value("tok"), &none, &[]).unwrap();
    assert_eq!(out["authorization"], "Bearer tok");
    let out = build(
        &UpstreamAuth::Byok {
            scheme: StaticScheme::ApiKey,
        },
        &value("mine"),
        &none,
        &[],
    )
    .unwrap();
    assert_eq!(out["x-api-key"], "mine");
    assert!(
        build(&UpstreamAuth::None, &ResolvedSecret::None, &none, &[])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_secret_that_does_not_fit_the_variant_is_refused() {
    let none = inbound(&[], &[]);
    assert_eq!(
        build(
            &static_auth(StaticScheme::Bearer, None),
            &ResolvedSecret::None,
            &none,
            &[]
        ),
        Err(AuthBuildError::SecretMismatch)
    );
    assert_eq!(
        build(&UpstreamAuth::None, &value("stray"), &none, &[]),
        Err(AuthBuildError::SecretMismatch)
    );
    assert_eq!(
        build(&UpstreamAuth::TruePassthrough, &value("stray"), &none, &[]),
        Err(AuthBuildError::SecretMismatch)
    );
}

#[tokio::test]
async fn sigv4_signs_each_request_with_fresh_timestamp() {
    // Vector: AWS Signature V4 test suite `get-vanilla`
    // (https://docs.aws.amazon.com/general/latest/gr/signature-v4-test-suite.html), checked 2026-11.
    let signer = SigV4Signer::new(suite_aws(), "us-east-1", "service").unwrap();
    let mut req = http::Request::get("https://example.amazonaws.com/")
        .body(Bytes::new())
        .unwrap();
    let at = "2015-08-30T12:36:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .into();
    signer.sign_at(&mut req, at).await.unwrap();
    assert_eq!(
        req.headers()["authorization"],
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, \
         SignedHeaders=host;x-amz-date, \
         Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
    );

    let mut stamps = Vec::new();
    for _ in 0..2 {
        let mut req = http::Request::get("https://example.amazonaws.com/")
            .body(Bytes::new())
            .unwrap();
        signer.sign(&mut req).await.unwrap();
        stamps.push(req.headers()["x-amz-date"].to_str().unwrap().to_owned());
        tokio::time::sleep(Duration::from_millis(1100)).await;
    }
    assert_ne!(stamps[0], stamps[1]);
    assert_ne!(stamps[0], "20150830T123600Z");
}

#[test]
fn sigv4_variant_yields_a_signer_and_no_static_authorization() {
    let auth = UpstreamAuth::AwsSigv4 {
        region: "us-east-1".to_owned(),
        service: "bedrock-agentcore".to_owned(),
        role_arn: None,
        session_name: None,
    };
    let url = configured();
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let mut with_override = spec(&auth, &url, &statics, &[], &vars);
    with_override.allow_caller_override = true;
    let ctx = inbound(&[("x-mcp-docs-authorization", "Bearer caller")], &[]);
    let out = HeaderBuilder::build(
        &with_override,
        &ResolvedSecret::Aws(suite_aws()),
        &url,
        &ctx,
    )
    .unwrap();
    assert!(out.signer.is_some());
    assert!(out.headers.is_empty());
    assert!(out.signer.unwrap().identity().contains("bedrock-agentcore"));
}

#[test]
fn gateway_credentials_are_never_forwarded_upstream() {
    let forward = names(&[
        "Authorization",
        "Cookie",
        "X-LiteLLM-Api-Key",
        "X-Api-Key",
        "x-trace-id",
    ]);
    let cases = [
        inbound(
            &[("authorization", GATEWAY_KEY), ("x-trace-id", "t-1")],
            &["authorization"],
        ),
        inbound(
            &[
                ("cookie", "litellm_session=ui-session-secret"),
                ("x-trace-id", "t-1"),
            ],
            &["cookie"],
        ),
        inbound(
            &[
                ("authorization", "Bearer bridge-token-secret"),
                ("x-trace-id", "t-1"),
            ],
            &["authorization"],
        ),
        inbound(
            &[("x-litellm-api-key", "sk-other"), ("x-trace-id", "t-1")],
            &["x-litellm-api-key"],
        ),
        inbound(
            &[("x-api-key", "sk-anthropic-style"), ("x-trace-id", "t-1")],
            &["x-api-key"],
        ),
    ];
    let variants = [
        UpstreamAuth::TruePassthrough,
        UpstreamAuth::OauthDelegate { dcr_bridge: false },
        UpstreamAuth::OauthPassthrough,
        static_auth(StaticScheme::ApiKey, None),
    ];
    for ctx in &cases {
        for auth in &variants {
            let secret = if matches!(auth, UpstreamAuth::Static { .. }) {
                value("static-key")
            } else {
                ResolvedSecret::None
            };
            let out = build(auth, &secret, ctx, &forward).unwrap();
            for (name, forwarded) in &out {
                for leaked in [
                    "sk-gateway",
                    "ui-session",
                    "bridge-token",
                    "sk-other",
                    "sk-anthropic-style",
                ] {
                    assert!(
                        !forwarded.contains(leaked),
                        "{name} leaked {leaked} via {auth:?}"
                    );
                }
            }
            assert_eq!(out.get("x-trace-id").map(String::as_str), Some("t-1"));
            assert!(!out.contains_key("cookie") && !out.contains_key("x-litellm-api-key"));
        }
    }
}

#[test]
fn delegate_forwards_only_the_authorization_that_is_not_a_gateway_credential() {
    let ctx = inbound(
        &[
            ("x-litellm-api-key", "sk-gateway"),
            ("authorization", "Bearer upstream-user-token"),
        ],
        &["x-litellm-api-key"],
    );
    for auth in [
        UpstreamAuth::TruePassthrough,
        UpstreamAuth::OauthDelegate { dcr_bridge: false },
        UpstreamAuth::OauthPassthrough,
    ] {
        let out = build(&auth, &ResolvedSecret::None, &ctx, &[]).unwrap();
        assert_eq!(
            out["authorization"], "Bearer upstream-user-token",
            "{auth:?}"
        );
    }
    let consumed = inbound(&[("authorization", GATEWAY_KEY)], &["authorization"]);
    let out = build(
        &UpstreamAuth::OauthDelegate { dcr_bridge: false },
        &ResolvedSecret::None,
        &consumed,
        &[],
    )
    .unwrap();
    assert!(out.is_empty());
}

#[test]
fn caller_override_only_for_opted_in_server_and_its_origin() {
    let url = configured();
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let auth = static_auth(StaticScheme::Bearer, None);
    let ctx = inbound(&[("x-mcp-docs-authorization", "Bearer caller-own")], &[]);
    let mut opted_in = spec(&auth, &url, &statics, &[], &vars);
    opted_in.allow_caller_override = true;
    let out = HeaderBuilder::build(&opted_in, &value("server-key"), &url, &ctx).unwrap();
    assert_eq!(built(&out)["authorization"], "Bearer caller-own");

    let default = spec(&auth, &url, &statics, &[], &vars);
    let out = HeaderBuilder::build(&default, &value("server-key"), &url, &ctx).unwrap();
    assert_eq!(built(&out)["authorization"], "Bearer server-key");

    let elsewhere = Url::parse("https://other.example.com/mcp").unwrap();
    assert_eq!(
        HeaderBuilder::build(&opted_in, &value("server-key"), &elsewhere, &ctx).err(),
        Some(AuthBuildError::OriginMismatch)
    );
    let other_alias = inbound(&[("x-mcp-other-authorization", "Bearer nope")], &[]);
    let out = HeaderBuilder::build(&opted_in, &value("server-key"), &url, &other_alias).unwrap();
    assert_eq!(built(&out)["authorization"], "Bearer server-key");
}

#[test]
fn global_x_mcp_auth_is_ignored() {
    let ctx = inbound(&[("x-mcp-auth", "Bearer global-secret")], &[]);
    let url = configured();
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let auth = static_auth(StaticScheme::Bearer, None);
    let forward = names(&["x-mcp-auth"]);
    let mut opted_in = spec(&auth, &url, &statics, &forward, &vars);
    opted_in.allow_caller_override = true;
    let out = HeaderBuilder::build(&opted_in, &value("server-key"), &url, &ctx).unwrap();
    let out = built(&out);
    assert_eq!(out["authorization"], "Bearer server-key");
    assert!(out.values().all(|v| !v.contains("global-secret")));
    assert_eq!(out.len(), 1);
}

#[test]
fn forward_headers_reject_control_characters_and_oversize_values() {
    let mut headers = HeaderMap::new();
    headers.insert("x-tab", HeaderValue::from_bytes(b"a\tb").unwrap());
    headers.insert("x-obs", HeaderValue::from_bytes(b"caf\xe9").unwrap());
    headers.insert("x-huge", HeaderValue::from_str(&"a".repeat(5000)).unwrap());
    headers.insert("x-edge", HeaderValue::from_str(&"a".repeat(4096)).unwrap());
    headers.insert("x-ok", HeaderValue::from_static("fine"));
    let ctx = InboundHeaders {
        headers,
        consumed: HashSet::new(),
    };
    let forward = names(&["x-tab", "x-obs", "x-huge", "x-edge", "x-ok"]);
    let out = build(&UpstreamAuth::None, &ResolvedSecret::None, &ctx, &forward).unwrap();
    assert_eq!(out.keys().cloned().collect::<Vec<_>>(), ["x-edge", "x-ok"]);
}

#[test]
fn forward_headers_never_include_authorization_cookie_or_x_litellm() {
    let ctx = inbound(
        &[
            ("authorization", "Bearer a"),
            ("proxy-authorization", "Basic b"),
            ("cookie", "c=1"),
            ("x-litellm-team", "t"),
            ("x-mcp-docs-authorization", "Bearer o"),
            ("mcp-session-id", "s"),
            ("host", "evil"),
            ("x-custom", "ok"),
        ],
        &[],
    );
    let forward = names(&[
        "Authorization",
        "Proxy-Authorization",
        "Cookie",
        "X-LiteLLM-Team",
        "x-mcp-docs-authorization",
        "Mcp-Session-Id",
        "Host",
        "X-Custom",
    ]);
    let out = build(&UpstreamAuth::None, &ResolvedSecret::None, &ctx, &forward).unwrap();
    assert_eq!(
        out,
        BTreeMap::from([("x-custom".to_owned(), "ok".to_owned())])
    );
}

#[test]
fn passthrough_forwards_only_to_configured_origin() {
    let url = configured();
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let ctx = inbound(&[("authorization", "Bearer user-upstream")], &[]);
    for auth in [
        UpstreamAuth::TruePassthrough,
        UpstreamAuth::OauthDelegate { dcr_bridge: false },
        UpstreamAuth::OauthPassthrough,
    ] {
        let spec = spec(&auth, &url, &statics, &[], &vars);
        for elsewhere in [
            "https://evil.example.com/mcp",
            "http://mcp.example.com/mcp",
            "https://mcp.example.com:8443/mcp",
        ] {
            let target = Url::parse(elsewhere).unwrap();
            assert_eq!(
                HeaderBuilder::build(&spec, &ResolvedSecret::None, &target, &ctx).err(),
                Some(AuthBuildError::OriginMismatch),
                "{auth:?} {elsewhere}"
            );
        }
        let same = Url::parse("https://mcp.example.com:443/other/path").unwrap();
        let out = HeaderBuilder::build(&spec, &ResolvedSecret::None, &same, &ctx).unwrap();
        assert_eq!(built(&out)["authorization"], "Bearer user-upstream");
    }
}

#[test]
fn unresolved_variable_is_never_sent() {
    let url = configured();
    let auth = UpstreamAuth::None;
    let statics = BTreeMap::from([("X-Tenant".to_owned(), "t-${TENANT}-${REGION}".to_owned())]);
    let ctx = inbound(&[], &[]);
    let mut vars = Resolved::new();
    vars.insert("TENANT".to_owned(), SecretValue::new("acme"));
    let err = HeaderBuilder::build(
        &spec(&auth, &url, &statics, &[], &vars),
        &ResolvedSecret::None,
        &url,
        &ctx,
    )
    .err()
    .unwrap();
    assert_eq!(
        err,
        AuthBuildError::UnresolvedVariable(vec!["REGION".to_owned()])
    );
    vars.insert("REGION".to_owned(), SecretValue::new("eu"));
    let out = HeaderBuilder::build(
        &spec(&auth, &url, &statics, &[], &vars),
        &ResolvedSecret::None,
        &url,
        &ctx,
    )
    .unwrap();
    assert_eq!(built(&out)["x-tenant"], "t-acme-eu");
}

#[test]
fn static_headers_cannot_override_transport_headers_and_win_over_forwarded_ones() {
    let url = configured();
    let (vars, ctx) = (
        Resolved::new(),
        inbound(&[("x-tenant", "from-caller")], &[]),
    );
    let auth = UpstreamAuth::None;
    for reserved in ["Mcp-Session-Id", "Host", "Content-Length"] {
        let statics = BTreeMap::from([(reserved.to_owned(), "x".to_owned())]);
        assert_eq!(
            HeaderBuilder::build(
                &spec(&auth, &url, &statics, &[], &vars),
                &ResolvedSecret::None,
                &url,
                &ctx
            )
            .err(),
            Some(AuthBuildError::ReservedHeader),
            "{reserved}"
        );
    }
    let statics = BTreeMap::from([("x-tenant".to_owned(), "from-admin".to_owned())]);
    let forward = names(&["x-tenant"]);
    let out = HeaderBuilder::build(
        &spec(&auth, &url, &statics, &forward, &vars),
        &ResolvedSecret::None,
        &url,
        &ctx,
    )
    .unwrap();
    assert_eq!(built(&out)["x-tenant"], "from-admin");
}

#[test]
fn debug_of_header_builder_redacts_secrets() {
    let ctx = inbound(&[("authorization", GATEWAY_KEY)], &["authorization"]);
    let secret = value("super-secret-static-key");
    let out = build(&static_auth(StaticScheme::Bearer, None), &secret, &ctx, &[]).unwrap();
    assert_eq!(out["authorization"], "Bearer super-secret-static-key");
    let url = configured();
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let auth = static_auth(StaticScheme::Bearer, None);
    let result = HeaderBuilder::build(
        &spec(&auth, &url, &statics, &[], &vars),
        &secret,
        &url,
        &ctx,
    )
    .unwrap();
    for shown in [
        format!("{secret:?}"),
        format!("{result:?}"),
        format!("{ctx:?}"),
        format!("{:?}", spec(&auth, &url, &statics, &[], &vars)),
        format!("{:?}", suite_aws()),
        format!(
            "{:?}",
            SigV4Signer::new(suite_aws(), "us-east-1", "service").unwrap()
        ),
    ] {
        for leaked in ["super-secret-static-key", "sk-gateway", SUITE_SECRET_KEY] {
            assert!(!shown.contains(leaked), "{leaked} leaked in {shown}");
        }
    }
}

fn connector() -> McpUpstreamConnector {
    let net: ipnet::IpNet = "127.0.0.0/8".parse().unwrap();
    McpUpstreamConnector::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        ConnectorConfig {
            global_policy: UrlPolicy::with_allowed(vec![net]),
            org_policy: UrlPolicy::public_only(),
            limits: BackendLimits {
                max_response_bytes: 1 << 20,
                max_sse_event_bytes: 64 << 10,
                request_timeout: Duration::from_secs(5),
                connect_timeout: Duration::from_secs(2),
            },
            max_pooled: 8,
            idle_ttl: Duration::from_secs(60),
        },
    )
}

fn server(url: &Url, auth: UpstreamAuth) -> McpServerDef {
    McpServerDef {
        owner_org: None,
        name: "fake".to_owned(),
        alias: Some("docs".to_owned()),
        short_prefix: None,
        transport: UpstreamTransport::Http,
        url: Some(url.clone()),
        protocol: ProtocolPin::Fixed(ProtocolVersion::V2025_11_25),
        stdio_spec: None,
        openapi_spec: None,
        auth,
        static_headers: BTreeMap::new(),
        forward_headers: vec!["Authorization".to_owned()],
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

fn ctx() -> CallContext {
    CallContext {
        request_id: "r".to_owned(),
        principal_ref: None,
        deadline: Duration::from_secs(5),
        cancel: CancellationToken::new(),
        caller: CallerScope::default(),
        server_requests: None,
    }
}

#[tokio::test]
async fn gateway_credential_never_reaches_the_upstream_over_http() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let url = fake.url().unwrap();
    let def = server(&url, UpstreamAuth::OauthDelegate { dcr_bridge: false });
    let ctx_in = inbound(
        &[
            ("authorization", GATEWAY_KEY),
            ("cookie", "litellm_session=ui-session-secret"),
        ],
        &["authorization", "cookie"],
    );
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let header_spec = HeaderSpec {
        auth: &def.auth,
        alias: def.alias.as_deref(),
        configured: &url,
        allow_caller_override: false,
        static_headers: &statics,
        forward_headers: &def.forward_headers,
        variables: &vars,
    };
    let built = HeaderBuilder::build(&header_spec, &ResolvedSecret::None, &url, &ctx_in).unwrap();
    let cred = ResolvedCredential {
        headers: built.headers,
        kind: CredentialSource::Passthrough,
        signer: built.signer,
    };
    let client = connector()
        .connect(&def, &cred, None, &ctx())
        .await
        .unwrap();
    client
        .list_tools(None, &CancellationToken::new())
        .await
        .unwrap();
    let seen = fake.authorizations();
    assert!(!seen.is_empty());
    assert!(seen.iter().all(Option::is_none), "{seen:?}");
}

#[tokio::test]
async fn sigv4_requests_reach_the_upstream_signed() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let url = fake.url().unwrap();
    let auth = UpstreamAuth::AwsSigv4 {
        region: "us-east-1".to_owned(),
        service: "bedrock-agentcore".to_owned(),
        role_arn: None,
        session_name: None,
    };
    let def = server(&url, auth);
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let header_spec = HeaderSpec {
        auth: &def.auth,
        alias: None,
        configured: &url,
        allow_caller_override: false,
        static_headers: &statics,
        forward_headers: &[],
        variables: &vars,
    };
    let built = HeaderBuilder::build(
        &header_spec,
        &ResolvedSecret::Aws(suite_aws()),
        &url,
        &inbound(&[], &[]),
    )
    .unwrap();
    let cred = ResolvedCredential {
        headers: built.headers,
        kind: CredentialSource::Platform,
        signer: built.signer,
    };
    let client = connector()
        .connect(&def, &cred, None, &ctx())
        .await
        .unwrap();
    client
        .list_tools(None, &CancellationToken::new())
        .await
        .unwrap();
    let seen = fake.authorizations();
    assert!(!seen.is_empty());
    for auth in seen {
        let auth = auth.unwrap();
        assert!(
            auth.starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
                && auth.contains("/us-east-1/bedrock-agentcore/"),
            "{auth}"
        );
    }
}

#[test]
fn sigv4_signer_refuses_unusable_region_or_service() {
    for (region, service) in [("bad region!", "svc"), ("", "svc"), ("us-east-1", "")] {
        assert!(
            SigV4Signer::new(suite_aws(), region, service).is_err(),
            "{region} {service}"
        );
    }
}
