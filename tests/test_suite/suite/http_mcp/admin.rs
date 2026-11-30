//! Management routes of the MCP gateway (plan P7 Task 32): the network introspection endpoint.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::ConnectInfo;
use http::request::Parts;
use http::{Request, StatusCode};
use http_body_util::BodyExt;
use litellm_api_http::admin::error::AdminError;
use litellm_api_http::admin::extract::{AdminAuthority, AdminCaller};
use litellm_api_http::admin::mcp_network::{InternalRanges, router};
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::admin::Actor;
use litellm_domain::authz::{Caller, Subject};
use serde_json::Value;
use tower::ServiceExt;

/// An administration authority that accepts the master key and resolves the context through the
/// real trusted proxy logic.
#[derive(Clone)]
struct MasterOnly(TrustedProxies);

impl AdminAuthority for MasterOnly {
    async fn authenticate(&self, parts: &Parts) -> Result<AdminCaller, AdminError> {
        let peer = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|connected| connected.0)
            .unwrap();
        Ok(AdminCaller {
            actor: Actor {
                subject: Subject {
                    caller: Caller::MasterKey,
                    grants: Vec::new(),
                },
                audit_id: "master".to_owned(),
            },
            ctx: request_context(
                parts,
                peer,
                &self.0,
                "/admin/v1/network/client-ip",
                &[],
                &[],
            ),
        })
    }
}

fn app(trusted: &[&str]) -> axum::Router {
    let proxies = TrustedProxies {
        cidrs: trusted.iter().map(|c| c.parse().unwrap()).collect(),
        xff_hops: 1,
    };
    router(
        MasterOnly(proxies.clone()),
        Arc::new(InternalRanges(vec!["10.0.0.0/8".parse().unwrap()])),
        PublicEdge {
            trusted_proxies: proxies,
            cookies: CookieConfig {
                secure: false,
                domain: None,
            },
        },
    )
}

async fn ask(app: &axum::Router, peer: [u8; 4], forwarded: Option<&str>) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .uri("/admin/v1/network/client-ip")
        .header("host", "gateway.test")
        .header("authorization", "Bearer master");
    if let Some(forwarded) = forwarded {
        builder = builder.header("x-forwarded-for", forwarded);
    }
    let mut request = builder.body(Body::empty()).unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from((peer, 50_000))));
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn client_ip_endpoint_reports_internal_cidr_hit_without_trusting_xff_from_untrusted_peer() {
    let app = app(&["192.168.0.0/16"]);
    // A peer that is not a trusted proxy is the client, whatever it claims in the header.
    let (status, body) = ask(&app, [203, 0, 113, 9], Some("10.1.2.3")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["client_ip"], "203.0.113.9");
    assert_eq!(body["internal"], false);
    assert_eq!(body["trusted_peer"], false);
    // A trusted proxy's forwarded client is believed.
    let (_, body) = ask(&app, [192, 168, 0, 5], Some("10.1.2.3")).await;
    assert_eq!(body["client_ip"], "10.1.2.3");
    assert_eq!(body["internal"], true);
    assert_eq!(body["trusted_peer"], true);
    // A direct internal peer is internal.
    let (_, body) = ask(&app, [10, 9, 9, 9], None).await;
    assert_eq!(body["internal"], true);
}
