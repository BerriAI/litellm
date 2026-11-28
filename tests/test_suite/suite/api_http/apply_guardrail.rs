//! `POST /v1/guardrails/{name}/apply` at the HTTP edge (plan Task 44; design §8.20.7): who may
//! call it, which bodies are refused before the use case runs, and the shape of the answer. The
//! use case is a recorder, so this checks the edge and nothing else.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};

use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode, header};
use futures_util::future::BoxFuture;
use litellm_api_http::apply_guardrail::{ApplyGuardrailApi, router};
use litellm_api_http::client_ip::TrustedProxies;
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::error::AppError;
use litellm_app::guardrails::apply::{
    ApplyOutcome, ApplyRequest, ApplyVerdict, GuardrailApply, InputType,
};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::integrations::Actor;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::block::GuardrailRef;
use litellm_domain::ids::GuardrailId;
use serde_json::{Value, json};
use tower::ServiceExt;
use ulid::Ulid;

use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::support::bounded;

struct KeyAuth(Arc<Principal>);

impl ApiAuthentication for KeyAuth {
    async fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        match creds {
            Some(creds) if creds.token().expose() == "good-key" => Ok(Arc::clone(&self.0)),
            Some(_) | None => Err(AuthError::Unauthenticated),
        }
    }

    async fn authenticate_admin(
        &self,
        _creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_mcp(
        &self,
        _: &ApiCredentials,
        _: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        Err(AuthError::Unauthenticated)
    }
}

struct Recorder {
    calls: Mutex<Vec<(String, ApplyRequest)>>,
    reply: Mutex<Option<Result<ApplyOutcome, AppError>>>,
}

impl GuardrailApply for Recorder {
    fn apply<'a>(
        &'a self,
        _principal: &'a Principal,
        name: &'a str,
        request: ApplyRequest,
    ) -> BoxFuture<'a, Result<ApplyOutcome, AppError>> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((name.to_owned(), request));
        let reply = self
            .reply
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or(Err(AppError::NotFound));
        Box::pin(std::future::ready(reply))
    }
}

fn outcome(texts: &[&str], verdict: ApplyVerdict) -> ApplyOutcome {
    ApplyOutcome {
        verdict,
        texts: texts.iter().map(|t| (*t).to_owned()).collect(),
        guardrail: GuardrailRef {
            id: GuardrailId::new(Ulid::new()),
            name: "probe".to_owned(),
            mode: Mode::PreCall,
        },
        detection: None,
        ratelimit: RateLimitHeaders::default(),
    }
}

async fn send(
    principal: Arc<Principal>,
    reply: Result<ApplyOutcome, AppError>,
    token: Option<&str>,
    body: Value,
) -> (StatusCode, Value, Arc<Recorder>) {
    let recorder = Arc::new(Recorder {
        calls: Mutex::new(Vec::new()),
        reply: Mutex::new(Some(reply)),
    });
    let app = router(ApplyGuardrailApi {
        auth: Arc::new(KeyAuth(principal)),
        apply: Arc::clone(&recorder) as Arc<dyn GuardrailApply>,
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
    });
    let mut request = Request::builder()
        .method("POST")
        .uri("/v1/guardrails/probe/apply")
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(token) = token {
        request = request.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    let mut request = request.body(Body::from(body.to_string())).unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 40_000))));
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        recorder,
    )
}

fn calls(recorder: &Recorder) -> usize {
    recorder
        .calls
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .len()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_edge_authenticates_parses_strictly_and_renders_the_envelope() {
    bounded(async {
        let rig = Rig::open("apply_http", Setup::default()).await;
        let principal = rig.stack.principal().await;

        let (status, _, recorder) = send(
            Arc::clone(&principal),
            Ok(outcome(&["x"], ApplyVerdict::Allow)),
            None,
            json!({ "text": "hi", "input_type": "request" }),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            calls(&recorder),
            0,
            "an unauthenticated call reaches nothing"
        );

        for body in [
            json!({ "text": "hi", "input_type": "request", "api_base": "http://evil.example" }),
            json!({ "text": "hi", "input_type": "request", "credential_id": "x" }),
            json!({ "text": "hi", "texts": ["a"], "input_type": "request" }),
            json!({ "text": "hi" }),
            json!({ "text": "hi", "input_type": "sideways" }),
        ] {
            let (status, _, recorder) = send(
                Arc::clone(&principal),
                Ok(outcome(&["x"], ApplyVerdict::Allow)),
                Some("good-key"),
                body.clone(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(calls(&recorder), 0, "{body}");
        }

        let (status, body, recorder) = send(
            Arc::clone(&principal),
            Ok(outcome(&["[masked]", "b"], ApplyVerdict::Modify)),
            Some("good-key"),
            json!({ "texts": ["a", "b"], "input_type": "response", "metadata": { "k": "v" } }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["response_text"], "[masked]");
        assert_eq!(body["texts"], json!(["[masked]", "b"]));
        assert_eq!(body["verdict"], "modify");
        assert_eq!(body["guardrail"]["name"], "probe");
        {
            let seen = recorder
                .calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            assert_eq!(seen[0].0, "probe");
            assert_eq!(seen[0].1.texts, ["a", "b"]);
            assert_eq!(seen[0].1.input_type, InputType::Response);
            assert_eq!(seen[0].1.metadata.get("k").map(String::as_str), Some("v"));
        }

        let (status, body, recorder) = send(
            Arc::clone(&principal),
            Ok(outcome(&["hi"], ApplyVerdict::Allow)),
            Some("good-key"),
            json!({ "text": "hi", "input_type": "request" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["texts"], json!(["hi"]));
        assert_eq!(
            recorder
                .calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)[0]
                .1
                .texts,
            ["hi"],
            "`text` is one entry of `texts`"
        );

        let (status, _, _) = send(
            principal,
            Err(AppError::NotFound),
            Some("good-key"),
            json!({ "text": "hi", "input_type": "request" }),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        rig.close().await;
    })
    .await;
}
