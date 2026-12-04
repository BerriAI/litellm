//! IBM watsonx Orchestrate (reference `litellm/a2a_protocol/providers/watsonx_orchestrate/`): a
//! REST runs API with a poll for the result. The credential is an API key the gateway exchanges
//! for a bearer token (IBM Cloud IAM, or the Cloud Pak for Data authorize endpoint of the
//! registered host); the key goes to the token endpoint only and never to the runs API.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_ports::a2a::{
    A2aError, AgentBridge, BridgeBackend, BridgeConfigError, BridgeCredential, BridgeReply,
    BridgeRequest,
};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

use super::{
    POLL_ATTEMPTS, POLL_INTERVAL, http_backend, json_bytes, json_object, origin_text,
    require_param, require_url, text_param, with_segments,
};
use crate::client::{BridgeHttp, HttpA2aClient};

pub const KIND: &str = "watsonx_orchestrate";
const IAM_URL: &str = "https://iam.cloud.ibm.com/identity/token";
const IAM_GRANT: &str = "urn:ibm:params:oauth:grant-type:apikey";
const TERMINAL: [&str; 5] = ["completed", "succeeded", "failed", "error", "cancelled"];
const SUCCEEDED: [&str; 2] = ["completed", "succeeded"];
const RUNS_PATH: [&str; 3] = ["v1", "orchestrate", "runs"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthMode {
    Cp4d,
    IbmCloud,
}

fn auth_mode(params: &Map<String, Value>) -> Result<AuthMode, BridgeConfigError> {
    match text_param(params, "auth_mode") {
        None | Some("cp4d") => Ok(AuthMode::Cp4d),
        Some("ibm_cloud") => Ok(AuthMode::IbmCloud),
        Some(_) => Err(BridgeConfigError("the agent's auth_mode is not known")),
    }
}

pub struct WatsonxOrchestrateBridge {
    client: Arc<HttpA2aClient>,
    /// The IBM Cloud token endpoint; `None` only if the constant did not parse, which refuses the call.
    iam_url: Option<Url>,
    poll_interval: Duration,
    poll_attempts: u32,
}

/// The path of the runs API below the host of the registered address.
fn runs_segments<'a>(instance: &'a str, tail: &[&'a str]) -> Vec<&'a str> {
    let mut segments = vec!["orchestrate", "cpd", "instances", instance];
    segments.extend(RUNS_PATH);
    segments.extend(tail);
    segments
}

impl WatsonxOrchestrateBridge {
    pub fn new(client: Arc<HttpA2aClient>) -> WatsonxOrchestrateBridge {
        WatsonxOrchestrateBridge {
            client,
            iam_url: Url::parse(IAM_URL).ok(),
            poll_interval: POLL_INTERVAL,
            poll_attempts: POLL_ATTEMPTS,
        }
    }

    /// The same bridge with another IAM address and poll timing, for a test against a local server.
    pub fn with_endpoints(
        mut self,
        iam_url: Url,
        poll_interval: Duration,
        poll_attempts: u32,
    ) -> WatsonxOrchestrateBridge {
        self.iam_url = Some(iam_url);
        self.poll_interval = poll_interval;
        self.poll_attempts = poll_attempts;
        self
    }

    async fn token(
        &self,
        request: &BridgeRequest<'_>,
        host: &Url,
        key: &SecretValue,
    ) -> Result<String, A2aError> {
        let mode = auth_mode(request.params).map_err(|_| A2aError::Refused)?;
        let (url, content_type, body) = match mode {
            AuthMode::IbmCloud => {
                let form = url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("grant_type", IAM_GRANT)
                    .append_pair("apikey", key.expose())
                    .finish();
                (
                    self.iam_url.clone().ok_or(A2aError::Refused)?,
                    "application/x-www-form-urlencoded",
                    Bytes::from(form),
                )
            }
            AuthMode::Cp4d => {
                let username = text_param(request.params, "username").ok_or(A2aError::Refused)?;
                let body = json_bytes(&json!({"username": username, "api_key": key.expose()}))?;
                (
                    with_segments(host, &["icp4d-api", "v1", "authorize"]),
                    "application/json",
                    body,
                )
            }
        };
        let answer = self
            .client
            .exchange(
                request.backend,
                BridgeHttp {
                    method: http::Method::POST,
                    url: &url,
                    headers: &[],
                    content_type: Some(content_type),
                    accept: "application/json",
                    body: Some(body),
                    sign: None,
                    agent_headers: false,
                },
            )
            .await?;
        let field = match mode {
            AuthMode::IbmCloud => "access_token",
            AuthMode::Cp4d => "token",
        };
        json_object(&answer)?
            .get(field)
            .and_then(Value::as_str)
            .filter(|token| !token.is_empty())
            .map(str::to_owned)
            .ok_or(A2aError::Malformed)
    }

    async fn run(&self, request: BridgeRequest<'_>) -> Result<BridgeReply, A2aError> {
        let host = http_backend(request.backend)?;
        let BridgeCredential::Header { value: key, .. } = &request.backend.credential else {
            return Err(A2aError::Refused);
        };
        let instance = text_param(request.params, "instance_id").ok_or(A2aError::Refused)?;
        let agent = text_param(request.params, "wxo_agent_id").ok_or(A2aError::Refused)?;
        let token = self.token(&request, host, key).await?;
        let auth = vec![(
            "Authorization".to_owned(),
            SecretValue::new(format!("Bearer {token}")),
        )];
        let mut body = json!({
            "agent_id": agent,
            "message": {
                "role": "user",
                "content": [{"response_type": "text", "text": request.text}],
            },
        });
        if let (Some(thread), Some(fields)) = (
            text_param(request.params, "thread_id"),
            body.as_object_mut(),
        ) {
            fields.insert("thread_id".to_owned(), json!(thread));
        }
        let started = self
            .send(
                request.backend,
                http::Method::POST,
                &with_segments(host, &runs_segments(instance, &[])),
                &auth,
                Some(json_bytes(&body)?),
            )
            .await?;
        let mut run = json_object(&started)?;
        if !is_terminal(&run) {
            let id = run_id(&run).ok_or(A2aError::Malformed)?.to_owned();
            let url = with_segments(host, &runs_segments(instance, &[&id]));
            run = self.poll(request.backend, &url, &auth).await?;
        }
        if !SUCCEEDED.contains(&status_of(&run)) {
            tracing::warn!(event = "wxo_run_not_successful", status = status_of(&run));
            return Err(A2aError::Status { status: 502 });
        }
        let text = result_text(&run).ok_or(A2aError::Malformed)?;
        Ok(BridgeReply { text, usage: None })
    }

    async fn send(
        &self,
        backend: &BridgeBackend,
        method: http::Method,
        url: &Url,
        auth: &[(String, SecretValue)],
        body: Option<Bytes>,
    ) -> Result<Bytes, A2aError> {
        self.client
            .exchange(
                backend,
                BridgeHttp {
                    method,
                    url,
                    headers: auth,
                    content_type: body.is_some().then_some("application/json"),
                    accept: "application/json",
                    body,
                    sign: None,
                    agent_headers: true,
                },
            )
            .await
    }

    async fn poll(
        &self,
        backend: &BridgeBackend,
        url: &Url,
        auth: &[(String, SecretValue)],
    ) -> Result<Map<String, Value>, A2aError> {
        for _ in 0..self.poll_attempts {
            tokio::time::sleep(self.poll_interval).await;
            let answer = self
                .send(backend, http::Method::GET, url, auth, None)
                .await?;
            let run = json_object(&answer)?;
            if is_terminal(&run) {
                return Ok(run);
            }
        }
        Err(A2aError::Timeout)
    }
}

fn status_of(run: &Map<String, Value>) -> &str {
    run.get("status")
        .and_then(Value::as_str)
        .unwrap_or_default()
}

fn is_terminal(run: &Map<String, Value>) -> bool {
    TERMINAL.contains(&status_of(run))
}

fn run_id(run: &Map<String, Value>) -> Option<&str> {
    ["run_id", "id"]
        .iter()
        .find_map(|key| run.get(*key).and_then(Value::as_str))
        .filter(|id| !id.is_empty())
}

/// The answer text of a finished run: `last_message.content[0].text`, else
/// `result.data.message.content[0].text`, else a `results` string. A finished run that holds none
/// of them has no answer the gateway can read.
fn result_text(run: &Map<String, Value>) -> Option<String> {
    let first_text = |message: Option<&Value>| -> Option<String> {
        message?
            .get("content")?
            .as_array()?
            .first()?
            .get("text")?
            .as_str()
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    first_text(run.get("last_message"))
        .or_else(|| {
            first_text(
                run.get("result")
                    .and_then(|result| result.get("data"))
                    .and_then(|data| data.get("message")),
            )
        })
        .or_else(|| {
            run.get("results")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        })
}

impl AgentBridge for WatsonxOrchestrateBridge {
    fn kind(&self) -> &'static str {
        KIND
    }

    fn validate(
        &self,
        params: &Map<String, Value>,
        url: Option<&Url>,
    ) -> Result<(), BridgeConfigError> {
        require_url(url)?;
        require_param(params, "instance_id", "the agent names no instance_id")?;
        require_param(params, "wxo_agent_id", "the agent names no wxo_agent_id")?;
        if auth_mode(params)? == AuthMode::Cp4d {
            require_param(params, "username", "a cp4d agent names no username")?;
        }
        Ok(())
    }

    /// The API key goes to the token endpoint: IAM for an IBM Cloud key, the registered host for a
    /// Cloud Pak for Data key.
    fn credential_origin(&self, params: &Map<String, Value>, url: Option<&Url>) -> Option<String> {
        match auth_mode(params).ok()? {
            AuthMode::IbmCloud => self.iam_url.as_ref().map(origin_text),
            AuthMode::Cp4d => url.map(origin_text),
        }
    }

    fn call<'a>(
        &'a self,
        request: BridgeRequest<'a>,
    ) -> BoxFuture<'a, Result<BridgeReply, A2aError>> {
        Box::pin(self.run(request))
    }
}
