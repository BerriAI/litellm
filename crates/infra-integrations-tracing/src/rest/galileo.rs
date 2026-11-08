//! The `galileo` driver (§8.19.2 A): one trace with one LLM span per usage event. With a project
//! key the traces go to the ingest endpoint under `Galileo-API-Key`. With a username and password
//! the driver logs in for a bearer token first, keeps it per credential, and logs in once more
//! when Galileo answers `401` for a token it had kept. Ids come from the event, so a
//! redelivered trace is the same trace.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderValue, Method, Request};
use litellm_domain::integrations::{
    BatchPolicy, DeliveryError, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::config_failure;
use litellm_ports::egress::EgressResponse;
use litellm_ports::integration::{ConfigError, DeliveryCx, IntegrationDriver};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use super::run::Run;
use super::{
    API_KEY, BATCH_BYTES, BATCH_LINGER, base_url, call, invalid, is_token, join, outcome,
    permanent, request, runs, secret, secret_header,
};

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];
pub const USERNAME: &str = "username";
pub const PASSWORD: &str = "password";
const MAX_ID: usize = 128;
const MAX_TOKEN: usize = 8192;
const MAX_CACHED_TOKENS: usize = 256;
const UNAUTHORIZED: u16 = 401;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: String,
    project_id: String,
    log_stream_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GalileoConfig {
    pub endpoint: Url,
    pub project_id: String,
    pub log_stream_id: Option<String>,
}

impl GalileoConfig {
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        if !is_token(&wire.project_id, MAX_ID) {
            return Err(invalid("project_id"));
        }
        if wire
            .log_stream_id
            .as_deref()
            .is_some_and(|id| !is_token(id, MAX_ID))
        {
            return Err(invalid("log_stream_id"));
        }
        Ok(GalileoConfig {
            endpoint: base_url(&wire.endpoint, scope)?,
            project_id: wire.project_id,
            log_stream_id: wire.log_stream_id,
        })
    }
}

enum Auth<'a> {
    ProjectKey(&'a str),
    Login {
        username: &'a str,
        password: &'a str,
    },
}

fn auth_of(
    secrets: &std::collections::BTreeMap<String, SecretValue>,
) -> Result<Auth<'_>, DeliveryError> {
    if let Ok(key) = secret(secrets, API_KEY) {
        return Ok(Auth::ProjectKey(key));
    }
    Ok(Auth::Login {
        username: secret(secrets, USERNAME)?,
        password: secret(secrets, PASSWORD)?,
    })
}

fn trace(run: &Run) -> Value {
    let trace_id = run.uuid7("trace");
    let created = run.start.to_string();
    let reply = run.reply_text().unwrap_or_default();
    let status_code = if run.error_class.is_some() { 500 } else { 200 };
    let metrics = json!({
        "duration_ns": run.duration_nanos(),
        "num_input_tokens": run.prompt_tokens,
        "num_output_tokens": run.completion_tokens,
        "num_total_tokens": run.total_tokens(),
        "cost": run.cost_number(),
    });
    json!({
        "type": "trace",
        "id": trace_id,
        "name": "litellm",
        "created_at": created,
        "input": run.last_user_text().unwrap_or_default(),
        "output": reply,
        "status_code": status_code,
        "metrics": metrics,
        "spans": [{
            "type": "llm",
            "id": run.uuid7("span"),
            "trace_id": trace_id,
            "parent_id": trace_id,
            "name": "litellm",
            "created_at": created,
            "input": run.input_messages(),
            "output": { "role": "assistant", "content": reply },
            "status_code": status_code,
            "model": run.model,
            "metrics": metrics,
            "tags": run.tags,
        }],
    })
}

fn token_key(endpoint: &Url, username: &str, password: &str) -> String {
    let digest = Sha256::new()
        .chain_update(endpoint.origin().ascii_serialization().as_bytes())
        .chain_update([0])
        .chain_update(username.as_bytes())
        .chain_update([0])
        .chain_update(password.as_bytes())
        .finalize();
    hex::encode(digest)
}

pub struct GalileoDriver {
    tokens: Mutex<HashMap<String, SecretValue>>,
}

impl GalileoDriver {
    pub fn new(_deps: &DriverDeps) -> Self {
        Self {
            tokens: Mutex::new(HashMap::new()),
        }
    }

    fn cached(&self, key: &str) -> Option<SecretValue> {
        self.tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .cloned()
    }

    fn keep(&self, key: String, token: SecretValue) {
        let mut tokens = self.tokens.lock().unwrap_or_else(PoisonError::into_inner);
        if tokens.len() >= MAX_CACHED_TOKENS {
            tokens.clear();
        }
        tokens.insert(key, token);
    }

    fn forget(&self, key: &str) {
        self.tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
    }
}

async fn login(
    cx: &DeliveryCx<'_>,
    config: &GalileoConfig,
    username: &str,
    password: &str,
) -> Result<SecretValue, DeliveryError> {
    let form = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("username", username)
        .append_pair("password", password)
        .finish();
    let login = Request::builder()
        .method(Method::POST)
        .uri(join(&config.endpoint, "login"))
        .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
        .header(ACCEPT, "application/json")
        .body(Bytes::from(form))
        .map_err(|_| permanent("request_invalid"))?;
    let answer = call(cx, login).await?;
    outcome(&answer, cx.now)?;
    serde_json::from_slice::<Value>(&answer.body)
        .ok()
        .and_then(|body| body.get("access_token")?.as_str().map(str::to_owned))
        .filter(|token| {
            !token.is_empty() && token.len() <= MAX_TOKEN && HeaderValue::from_str(token).is_ok()
        })
        .map(SecretValue::new)
        .ok_or_else(|| permanent("login_failed"))
}

impl GalileoDriver {
    async fn traces(
        &self,
        cx: &DeliveryCx<'_>,
        url: &str,
        header: (http::HeaderName, HeaderValue),
        body: &Value,
    ) -> Result<EgressResponse, DeliveryError> {
        call(cx, request(Method::POST, url, &[header], body)?).await
    }

    async fn deliver(
        &self,
        cx: &DeliveryCx<'_>,
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let config = GalileoConfig::parse(&cx.cfg.config, &cx.cfg.scope)
            .map_err(|error| config_failure(&error))?;
        let selected = runs(&cx.cfg.scope, batch, &CONSUMED)?;
        if selected.is_empty() {
            return Ok(());
        }
        let auth = auth_of(&cx.cfg.secrets)?;
        let mut body = json!({
            "traces": selected.iter().map(|(_, run)| trace(run)).collect::<Vec<_>>(),
            "logging_method": "api_direct",
            "reliable": false,
            "is_complete": true,
        });
        if let (Some(stream), Value::Object(fields)) = (&config.log_stream_id, &mut body) {
            fields.insert("log_stream_id".to_owned(), json!(stream));
        }
        let project = &config.project_id;
        let answer = match auth {
            Auth::ProjectKey(key) => {
                let url = join(&config.endpoint, &format!("ingest/traces/{project}"));
                self.traces(cx, &url, secret_header("galileo-api-key", "", key)?, &body)
                    .await?
            }
            Auth::Login { username, password } => {
                let url = join(&config.endpoint, &format!("v2/projects/{project}/traces"));
                self.with_login(cx, &config, (username, password), &url, &body)
                    .await?
            }
        };
        outcome(&answer, cx.now)
    }

    async fn with_login(
        &self,
        cx: &DeliveryCx<'_>,
        config: &GalileoConfig,
        (username, password): (&str, &str),
        url: &str,
        body: &Value,
    ) -> Result<EgressResponse, DeliveryError> {
        let key = token_key(&config.endpoint, username, password);
        let (token, kept) = match self.cached(&key) {
            Some(token) => (token, true),
            None => {
                let token = login(cx, config, username, password).await?;
                self.keep(key.clone(), token.clone());
                (token, false)
            }
        };
        let bearer = secret_header("authorization", "Bearer ", token.expose())?;
        let answer = self.traces(cx, url, bearer, body).await?;
        if answer.status != UNAUTHORIZED {
            return Ok(answer);
        }
        self.forget(&key);
        if !kept {
            return Ok(answer);
        }
        let fresh = login(cx, config, username, password).await?;
        self.keep(key, fresh.clone());
        self.traces(
            cx,
            url,
            secret_header("authorization", "Bearer ", fresh.expose())?,
            body,
        )
        .await
    }
}

impl IntegrationDriver for GalileoDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::Galileo
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy {
            max_events: 1,
            max_bytes: BATCH_BYTES,
            max_linger: BATCH_LINGER,
        }
    }

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(self.deliver(cx, batch))
    }

    fn validate<'a>(&'a self, cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move {
            GalileoConfig::parse(&cx.cfg.config, &cx.cfg.scope)?;
            let held = |name: &str| {
                cx.cfg
                    .secrets
                    .get(name)
                    .is_some_and(|value| !value.expose().is_empty())
            };
            if held(API_KEY) || (held(USERNAME) && held(PASSWORD)) {
                return Ok(());
            }
            let missing = if held(USERNAME) {
                PASSWORD
            } else if held(PASSWORD) {
                USERNAME
            } else {
                API_KEY
            };
            Err(ConfigError::MissingSecret {
                name: missing.to_owned(),
            })
        })
    }
}
