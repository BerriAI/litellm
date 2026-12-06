//! Token providers against a real identity service (plan P5 Task 14, E-LIVE-1): the exchange of
//! a client secret, an API key, a signed assertion or the host's identity JWT for an access token,
//! with the service's own bytes, then one chat round trip that the vendor accepts the token for.
//! The token is obtained by the same `CloudIdentities` calls the gateway's token sources make
//! (workload identity through `federation_for`, the selection the gateway applies). Without the
//! variables the cases are skipped and recorded in `skipped.tsv`; the acceptance rows stay
//! "implementing" until they run.

use std::sync::Arc;

use bytes::Bytes;
use litellm_domain::credential::{WorkloadIdentityPayload, WorkloadProvider};
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_cloud_auth::workload_identity::federation_for;
use litellm_infra_http::{
    Egress, HttpClients, HttpConfig, PoolKey, TlsProfile, TrustRoots, UrlPolicy,
};
use litellm_infra_providers_anthropic::PROVIDER_ID as ANTHROPIC_ID;
use litellm_infra_providers_openai::OPENAI_ID;
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

const SAP: &str = "e2e::p5_token_live::sap";
const GIGACHAT: &str = "e2e::p5_token_live::gigachat";
const DATABRICKS_M2M: &str = "e2e::p5_token_live::databricks_m2m";
const IBM_IAM: &str = "e2e::p5_token_live::ibm_iam";
const WORKLOAD_IDENTITY_ANTHROPIC: &str = "e2e::p5_token_live::workload_identity_anthropic";
const WORKLOAD_IDENTITY_OPENAI: &str = "e2e::p5_token_live::workload_identity_openai";

/// The prompt of every round trip; the answer's text is only required to be non-empty.
pub(crate) const PROMPT: &str = "Reply with the single word: ok";
const MAX_REPLY_BYTES: usize = 1024 * 1024;
/// GigaChat's token endpoint (reference `gigachat/authenticator.py` `GIGACHAT_AUTH_URL`).
const GIGACHAT_TOKEN_URL: &str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth";
/// GigaChat's chat endpoint (reference `gigachat/utils.py` default api base).
const GIGACHAT_CHAT_URL: &str = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions";
const GIGACHAT_MODEL: &str = "GigaChat";
/// The watsonx `version` query (reference `litellm.WATSONX_DEFAULT_API_VERSION`).
const WATSONX_API_VERSION: &str = "2024-03-13";
const ANTHROPIC_MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const OPENAI_CHAT_URL: &str = "https://api.openai.com/v1/chat/completions";

fn clients() -> HttpClients {
    HttpClients::new(HttpConfig::default()).unwrap()
}

/// The token egress of a gateway that reaches the public internet directly.
pub(crate) fn public_egress() -> TokenEgress {
    TokenEgress::new(clients(), UrlPolicy::public_only(), Egress::Direct)
}

/// A JSON POST to `url` with `headers`.
pub(crate) fn post_json(url: &str, headers: &[(&str, &str)], body: &Value) -> http::Request<Bytes> {
    let mut builder = http::Request::post(url).header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    builder
        .body(Bytes::from(serde_json::to_vec(body).unwrap()))
        .unwrap()
}

/// Sends `request` through a pooled outbound client under the public-only policy and answers the
/// status with the body, as JSON when it parses and as a JSON string otherwise.
pub(crate) async fn send(
    case: &str,
    request: http::Request<Bytes>,
    tls: TlsProfile,
) -> (http::StatusCode, Value) {
    let url = Url::parse(&request.uri().to_string()).unwrap();
    let key = PoolKey {
        purpose: case.to_owned(),
        origin: PoolKey::origin_of(&url).unwrap(),
        tls,
        credential: None,
    };
    let client = clients().client(key, UrlPolicy::public_only()).unwrap();
    let response = client.send(request).await.unwrap();
    let status = response.status;
    let body = response.bytes_limited(MAX_REPLY_BYTES).await.unwrap();
    let parsed = serde_json::from_slice(&body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).into_owned()));
    (status, parsed)
}

/// The round trip succeeded and the answer has non-empty text at `pointer`.
pub(crate) fn assert_answered(case: &str, status: http::StatusCode, body: &Value, pointer: &str) {
    assert_eq!(status, http::StatusCode::OK, "{case}: {body}");
    let text = body.pointer(pointer).and_then(Value::as_str);
    assert!(
        text.is_some_and(|text| !text.trim().is_empty()),
        "{case}: no answer text at {pointer}: {body}"
    );
}

fn bearer(token: &SecretValue) -> String {
    format!("Bearer {}", token.expose())
}

fn openai_messages() -> Value {
    json!([{ "role": "user", "content": PROMPT }])
}

#[tokio::test]
async fn sap() {
    let Some(env) = live::require(
        SAP,
        &[
            "LITELLM_TEST_SAP_TOKEN_URL",
            "LITELLM_TEST_SAP_CLIENT_ID",
            "LITELLM_TEST_SAP_CLIENT_SECRET",
            "LITELLM_TEST_SAP_DEPLOYMENT_URL",
            "LITELLM_TEST_SAP_RESOURCE_GROUP",
            "LITELLM_TEST_SAP_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    let token_url = Url::parse(&env["LITELLM_TEST_SAP_TOKEN_URL"]).unwrap();
    let token = CloudIdentities::new()
        .client_credentials(
            &public_egress(),
            &token_url,
            &env["LITELLM_TEST_SAP_CLIENT_ID"],
            &SecretValue::new(env["LITELLM_TEST_SAP_CLIENT_SECRET"].clone()),
            None,
        )
        .unwrap()
        .token()
        .await
        .unwrap();
    // The orchestration service's v2 completion (reference `sap/chat/transformation.py`).
    let url = format!(
        "{}/v2/completion",
        env["LITELLM_TEST_SAP_DEPLOYMENT_URL"].trim_end_matches('/')
    );
    let body = json!({
        "config": { "modules": { "prompt_templating": {
            "prompt": { "template": [{ "role": "user", "content": PROMPT }] },
            "model": {
                "name": env["LITELLM_TEST_SAP_MODEL"],
                "params": { "max_tokens": 16 },
                "version": "latest"
            }
        } } }
    });
    let authorization = bearer(&token);
    let request = post_json(
        &url,
        &[
            ("authorization", authorization.as_str()),
            (
                "ai-resource-group",
                env["LITELLM_TEST_SAP_RESOURCE_GROUP"].as_str(),
            ),
        ],
        &body,
    );
    let (status, reply) = send(SAP, request, TlsProfile::Default).await;
    assert_answered(
        SAP,
        status,
        &reply,
        "/final_result/choices/0/message/content",
    );
}

#[tokio::test]
async fn gigachat() {
    let Some(env) = live::require(
        GIGACHAT,
        &[
            "LITELLM_TEST_GIGACHAT_CLIENT_ID",
            "LITELLM_TEST_GIGACHAT_CLIENT_SECRET",
            "LITELLM_TEST_GIGACHAT_CA_PEM_FILE",
        ],
    )
    .unwrap() else {
        return;
    };
    // GigaChat's hosts chain to the Russian Trusted Root CA, which the platform roots lack; the
    // gateway takes it from the deployment's `ca_pem` the same way.
    let ca_pem = std::fs::read_to_string(&env["LITELLM_TEST_GIGACHAT_CA_PEM_FILE"]).unwrap();
    let roots = Arc::new(TrustRoots::from_pem(ca_pem.as_bytes()).unwrap());
    let egress = public_egress().with_trust_roots(Arc::clone(&roots));
    let token = CloudIdentities::new()
        .gigachat(
            &egress,
            &Url::parse(GIGACHAT_TOKEN_URL).unwrap(),
            &env["LITELLM_TEST_GIGACHAT_CLIENT_ID"],
            &SecretValue::new(env["LITELLM_TEST_GIGACHAT_CLIENT_SECRET"].clone()),
            None,
            Some(ca_pem.as_str()),
        )
        .unwrap()
        .token()
        .await
        .unwrap();
    let authorization = bearer(&token);
    let request = post_json(
        GIGACHAT_CHAT_URL,
        &[("authorization", authorization.as_str())],
        &json!({ "model": GIGACHAT_MODEL, "messages": openai_messages(), "max_tokens": 16 }),
    );
    let (status, reply) = send(GIGACHAT, request, TlsProfile::ExtraRoots(roots)).await;
    assert_answered(GIGACHAT, status, &reply, "/choices/0/message/content");
}

#[tokio::test]
async fn databricks_m2m() {
    let Some(env) = live::require(
        DATABRICKS_M2M,
        &[
            "LITELLM_TEST_DATABRICKS_HOST",
            "LITELLM_TEST_DATABRICKS_CLIENT_ID",
            "LITELLM_TEST_DATABRICKS_CLIENT_SECRET",
            "LITELLM_TEST_DATABRICKS_ENDPOINT",
        ],
    )
    .unwrap() else {
        return;
    };
    let host = Url::parse(&env["LITELLM_TEST_DATABRICKS_HOST"]).unwrap();
    let token = CloudIdentities::new()
        .databricks_m2m(
            &public_egress(),
            &host,
            &env["LITELLM_TEST_DATABRICKS_CLIENT_ID"],
            &SecretValue::new(env["LITELLM_TEST_DATABRICKS_CLIENT_SECRET"].clone()),
        )
        .unwrap()
        .token()
        .await
        .unwrap();
    // The serving endpoints' chat route (reference `databricks/chat/transformation.py`), with the
    // serving endpoint as the model.
    let url = format!(
        "{}/serving-endpoints/chat/completions",
        host.as_str().trim_end_matches('/')
    );
    let authorization = bearer(&token);
    let request = post_json(
        &url,
        &[("authorization", authorization.as_str())],
        &json!({
            "model": env["LITELLM_TEST_DATABRICKS_ENDPOINT"],
            "messages": openai_messages(),
            "max_tokens": 16
        }),
    );
    let (status, reply) = send(DATABRICKS_M2M, request, TlsProfile::Default).await;
    assert_answered(DATABRICKS_M2M, status, &reply, "/choices/0/message/content");
}

#[tokio::test]
async fn ibm_iam() {
    let Some(env) = live::require(
        IBM_IAM,
        &[
            "LITELLM_TEST_IBM_IAM_API_KEY",
            "LITELLM_TEST_WATSONX_URL",
            "LITELLM_TEST_WATSONX_PROJECT_ID",
            "LITELLM_TEST_WATSONX_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    let token = CloudIdentities::new()
        .ibm_iam(
            &public_egress(),
            &SecretValue::new(env["LITELLM_TEST_IBM_IAM_API_KEY"].clone()),
        )
        .token()
        .await
        .unwrap();
    // watsonx.ai text chat (reference `watsonx/chat/transformation.py`).
    let url = format!(
        "{}/ml/v1/text/chat?version={WATSONX_API_VERSION}",
        env["LITELLM_TEST_WATSONX_URL"].trim_end_matches('/')
    );
    let authorization = bearer(&token);
    let request = post_json(
        &url,
        &[("authorization", authorization.as_str())],
        &json!({
            "model_id": env["LITELLM_TEST_WATSONX_MODEL"],
            "project_id": env["LITELLM_TEST_WATSONX_PROJECT_ID"],
            "messages": openai_messages(),
            "max_tokens": 16
        }),
    );
    let (status, reply) = send(IBM_IAM, request, TlsProfile::Default).await;
    assert_answered(IBM_IAM, status, &reply, "/choices/0/message/content");
}

/// The access token of a gateway-wide workload identity credential for a deployment of
/// `provider`, selected and exchanged as the gateway's token source does.
async fn workload_identity_token(payload: WorkloadIdentityPayload, provider: &str) -> SecretValue {
    let (target, token_file) = federation_for(payload, false, provider).unwrap();
    CloudIdentities::new()
        .workload_identity(&public_egress(), target, &token_file)
        .unwrap()
        .token()
        .await
        .unwrap()
}

#[tokio::test]
async fn workload_identity_anthropic() {
    let Some(env) = live::require(
        WORKLOAD_IDENTITY_ANTHROPIC,
        &[
            "LITELLM_TEST_ANTHROPIC_WIF_TOKEN_FILE",
            "LITELLM_TEST_ANTHROPIC_WIF_FEDERATION_RULE_ID",
            "LITELLM_TEST_ANTHROPIC_WIF_ORGANIZATION_ID",
            "LITELLM_TEST_ANTHROPIC_WIF_SERVICE_ACCOUNT_ID",
            "LITELLM_TEST_ANTHROPIC_WIF_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    let payload = WorkloadIdentityPayload {
        provider: WorkloadProvider::Anthropic,
        audience: "https://api.anthropic.com".to_owned(),
        token_file: env["LITELLM_TEST_ANTHROPIC_WIF_TOKEN_FILE"].clone(),
        federation_rule_id: Some(env["LITELLM_TEST_ANTHROPIC_WIF_FEDERATION_RULE_ID"].clone()),
        organization_id: Some(env["LITELLM_TEST_ANTHROPIC_WIF_ORGANIZATION_ID"].clone()),
        workspace_id: None,
        identity_provider_id: None,
        service_account_id: Some(env["LITELLM_TEST_ANTHROPIC_WIF_SERVICE_ACCOUNT_ID"].clone()),
    };
    let token = workload_identity_token(payload, ANTHROPIC_ID).await;
    let authorization = bearer(&token);
    let request = post_json(
        ANTHROPIC_MESSAGES_URL,
        &[
            ("authorization", authorization.as_str()),
            ("anthropic-version", ANTHROPIC_VERSION),
        ],
        &json!({
            "model": env["LITELLM_TEST_ANTHROPIC_WIF_MODEL"],
            "max_tokens": 16,
            "messages": openai_messages()
        }),
    );
    let (status, reply) = send(WORKLOAD_IDENTITY_ANTHROPIC, request, TlsProfile::Default).await;
    assert_answered(
        WORKLOAD_IDENTITY_ANTHROPIC,
        status,
        &reply,
        "/content/0/text",
    );
}

#[tokio::test]
async fn workload_identity_openai() {
    let Some(env) = live::require(
        WORKLOAD_IDENTITY_OPENAI,
        &[
            "LITELLM_TEST_OPENAI_WIF_TOKEN_FILE",
            "LITELLM_TEST_OPENAI_WIF_IDENTITY_PROVIDER_ID",
            "LITELLM_TEST_OPENAI_WIF_SERVICE_ACCOUNT_ID",
            "LITELLM_TEST_OPENAI_WIF_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    let payload = WorkloadIdentityPayload {
        provider: WorkloadProvider::Openai,
        audience: "https://auth.openai.com".to_owned(),
        token_file: env["LITELLM_TEST_OPENAI_WIF_TOKEN_FILE"].clone(),
        federation_rule_id: None,
        organization_id: None,
        workspace_id: None,
        identity_provider_id: Some(env["LITELLM_TEST_OPENAI_WIF_IDENTITY_PROVIDER_ID"].clone()),
        service_account_id: Some(env["LITELLM_TEST_OPENAI_WIF_SERVICE_ACCOUNT_ID"].clone()),
    };
    let token = workload_identity_token(payload, OPENAI_ID).await;
    let authorization = bearer(&token);
    let request = post_json(
        OPENAI_CHAT_URL,
        &[("authorization", authorization.as_str())],
        &json!({
            "model": env["LITELLM_TEST_OPENAI_WIF_MODEL"],
            "messages": openai_messages(),
            "max_completion_tokens": 16
        }),
    );
    let (status, reply) = send(WORKLOAD_IDENTITY_OPENAI, request, TlsProfile::Default).await;
    assert_answered(
        WORKLOAD_IDENTITY_OPENAI,
        status,
        &reply,
        "/choices/0/message/content",
    );
}
