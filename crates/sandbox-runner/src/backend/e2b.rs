//! The e2b backend (design §8.23.6): `POST {api}/sandboxes`, the code-interpreter's `/execute`
//! NDJSON stream on the sandbox's own host, and `DELETE {api}/sandboxes/{id}`. The API key lives
//! only here, in a `SecretValue`, and is sent as a header; it is never part of the sandbox
//! environment, an error or a log line.

use std::time::Duration;

use async_trait::async_trait;
use hyper::Method;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use super::code_sandbox::{
    CodeOutput, CodeRun, CodeSandbox, CodeSandboxError, CodeSandboxSpec, MAX_OUTPUT_BYTES,
    SandboxHandle, collect_output, parse_messages, valid_sandbox_id,
};
use super::hosted_http::{HostedHttp, HostedHttpError, HttpReply};

pub const DEFAULT_API_BASE: &str = "https://api.e2b.app";
pub const DEFAULT_TEMPLATE: &str = "code-interpreter-v1";
pub const DEFAULT_DOMAIN: &str = "e2b.app";
const JUPYTER_PORT: u16 = 49999;
const BODY_SLACK: usize = 1024 * 1024;
const TOKEN_KEY: &str = "envd_access_token";
const TRAFFIC_KEY: &str = "traffic_access_token";

fn default_api_base() -> String {
    DEFAULT_API_BASE.to_owned()
}

fn default_template() -> String {
    DEFAULT_TEMPLATE.to_owned()
}

fn default_domain() -> String {
    DEFAULT_DOMAIN.to_owned()
}

fn default_request_timeout() -> u64 {
    330
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct E2bConfig {
    pub api_key: SecretValue,
    #[serde(default = "default_api_base")]
    pub api_base: String,
    #[serde(default = "default_template")]
    pub template: String,
    #[serde(default = "default_domain")]
    pub domain: String,
    #[serde(default)]
    pub sandbox_url_template: Option<String>,
    #[serde(default)]
    pub allow_plain_http: bool,
    #[serde(default = "default_request_timeout")]
    pub request_timeout_secs: u64,
}

#[derive(Debug)]
pub struct E2bBackend {
    cfg: E2bConfig,
    http: HostedHttp,
}

fn failure(error: HostedHttpError) -> CodeSandboxError {
    tracing::warn!(error = %error, "e2b call failed");
    CodeSandboxError::Unavailable
}

fn status_failure(reply: &HttpReply) -> CodeSandboxError {
    if reply.status >= 500 {
        CodeSandboxError::Unavailable
    } else {
        CodeSandboxError::Rejected(format!("e2b answered {}", reply.status))
    }
}

impl E2bBackend {
    pub fn new(cfg: E2bConfig) -> E2bBackend {
        let http = HostedHttp::new(
            Duration::from_secs(cfg.request_timeout_secs.max(1)),
            cfg.allow_plain_http,
        );
        E2bBackend { cfg, http }
    }

    fn api_url(&self, path: &str) -> Result<Url, CodeSandboxError> {
        Url::parse(&format!(
            "{}/{path}",
            self.cfg.api_base.trim_end_matches('/')
        ))
        .map_err(|_| CodeSandboxError::Unavailable)
    }

    fn sandbox_base(&self, id: &str, domain: &str) -> String {
        match &self.cfg.sandbox_url_template {
            Some(template) => template
                .replace("{id}", id)
                .replace("{port}", &JUPYTER_PORT.to_string())
                .replace("{domain}", domain),
            None => format!("https://{JUPYTER_PORT}-{id}.{domain}"),
        }
    }
}

fn access_of(handle: &SandboxHandle, key: &str) -> Option<String> {
    handle
        .access
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.expose().to_owned())
}

#[async_trait]
impl CodeSandbox for E2bBackend {
    fn name(&self) -> &'static str {
        "e2b"
    }

    async fn create(&self, spec: &CodeSandboxSpec) -> Result<SandboxHandle, CodeSandboxError> {
        if !spec.files.is_empty() {
            return Err(CodeSandboxError::Unsupported(
                "e2b sandboxes take no mounted files".to_owned(),
            ));
        }
        let body = json!({
            "templateID": spec.template.clone().unwrap_or_else(|| self.cfg.template.clone()),
            "timeout": spec.timeout.as_secs().max(1),
            "secure": true,
            "allow_internet_access": spec.allow_network,
        });
        let reply = self
            .http
            .request(
                Method::POST,
                &self.api_url("sandboxes")?,
                &[
                    ("X-API-Key", self.cfg.api_key.expose()),
                    ("Content-Type", "application/json"),
                ],
                Some(body.to_string().into_bytes()),
                BODY_SLACK,
            )
            .await
            .map_err(failure)?;
        if !(200..300).contains(&reply.status) {
            return Err(status_failure(&reply));
        }
        let data: Value =
            serde_json::from_slice(&reply.body).map_err(|_| CodeSandboxError::Unavailable)?;
        let id = data
            .get("sandboxID")
            .and_then(Value::as_str)
            .filter(|id| valid_sandbox_id(id))
            .ok_or(CodeSandboxError::Unavailable)?;
        let domain = data
            .get("domain")
            .and_then(Value::as_str)
            .filter(|d| !d.is_empty())
            .unwrap_or(&self.cfg.domain);
        let mut access = Vec::new();
        for (field, key) in [
            ("envdAccessToken", TOKEN_KEY),
            ("trafficAccessToken", TRAFFIC_KEY),
        ] {
            if let Some(token) = data
                .get(field)
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty())
            {
                access.push((key.to_owned(), SecretValue::new(token)));
            }
        }
        Ok(SandboxHandle {
            id: id.to_owned(),
            endpoint: Some(self.sandbox_base(id, domain)),
            access,
        })
    }

    async fn run(
        &self,
        handle: &SandboxHandle,
        run: &CodeRun,
    ) -> Result<CodeOutput, CodeSandboxError> {
        if run.language != "python" {
            return Err(CodeSandboxError::Unsupported(format!(
                "e2b runs python, not {}",
                run.language
            )));
        }
        let token = access_of(handle, TOKEN_KEY).ok_or_else(|| {
            CodeSandboxError::Rejected("the sandbox access token is missing".to_owned())
        })?;
        let base = handle
            .endpoint
            .as_deref()
            .ok_or(CodeSandboxError::Unavailable)?;
        let url = Url::parse(&format!("{}/execute", base.trim_end_matches('/')))
            .map_err(|_| CodeSandboxError::Unavailable)?;
        let traffic = access_of(handle, TRAFFIC_KEY);
        let mut headers: Vec<(&str, &str)> = vec![
            ("Content-Type", "application/json"),
            ("X-Access-Token", token.as_str()),
        ];
        if let Some(traffic) = traffic.as_deref() {
            headers.push(("E2B-Traffic-Access-Token", traffic));
        }
        let body = json!({"code": run.code, "context_id": null, "env_vars": null});
        let reply = self
            .http
            .request(
                Method::POST,
                &url,
                &headers,
                Some(body.to_string().into_bytes()),
                MAX_OUTPUT_BYTES + BODY_SLACK,
            )
            .await
            .map_err(failure)?;
        if !(200..300).contains(&reply.status) {
            return Err(status_failure(&reply));
        }
        Ok(collect_output(
            &parse_messages(&reply.body),
            reply.truncated,
        ))
    }

    async fn delete(&self, handle: &SandboxHandle) -> Result<bool, CodeSandboxError> {
        let reply = self
            .http
            .request(
                Method::DELETE,
                &self.api_url(&format!("sandboxes/{}", handle.id))?,
                &[("X-API-Key", self.cfg.api_key.expose())],
                None,
                BODY_SLACK,
            )
            .await
            .map_err(failure)?;
        match reply.status {
            404 => Ok(false),
            200..=299 => Ok(true),
            _ => Err(status_failure(&reply)),
        }
    }
}
