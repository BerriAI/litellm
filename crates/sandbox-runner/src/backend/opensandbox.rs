//! The opensandbox backend (design §8.23.6): the lifecycle API creates the sandbox with 1 CPU,
//! 2Gi and a deny-all network policy unless the request asks for the network, and the code runs
//! through the sandbox's execd endpoint as a server-sent event stream. The API key lives only
//! here, in a `SecretValue`.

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

pub const DEFAULT_TEMPLATE: &str = "opensandbox/code-interpreter:v1.1.0";
pub const DEFAULT_ENTRYPOINT: &str = "/opt/code-interpreter/code-interpreter.sh";
pub const EXECD_PORT: u16 = 44772;
const BODY_SLACK: usize = 1024 * 1024;

fn default_template() -> String {
    DEFAULT_TEMPLATE.to_owned()
}

fn default_entrypoint() -> Vec<String> {
    vec![DEFAULT_ENTRYPOINT.to_owned()]
}

fn default_cpu() -> String {
    "1".to_owned()
}

fn default_memory() -> String {
    "2Gi".to_owned()
}

fn default_ready_timeout() -> u64 {
    30
}

fn default_poll_ms() -> u64 {
    200
}

fn default_request_timeout() -> u64 {
    330
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenSandboxConfig {
    pub api_base: String,
    #[serde(default)]
    pub api_key: Option<SecretValue>,
    #[serde(default = "default_template")]
    pub template: String,
    #[serde(default = "default_entrypoint")]
    pub entrypoint: Vec<String>,
    #[serde(default = "default_cpu")]
    pub cpu: String,
    #[serde(default = "default_memory")]
    pub memory: String,
    #[serde(default = "default_ready_timeout")]
    pub ready_timeout_secs: u64,
    #[serde(default = "default_poll_ms")]
    pub poll_interval_ms: u64,
    #[serde(default)]
    pub allow_plain_http: bool,
    #[serde(default = "default_request_timeout")]
    pub request_timeout_secs: u64,
}

#[derive(Debug)]
pub struct OpenSandboxBackend {
    cfg: OpenSandboxConfig,
    http: HostedHttp,
}

fn failure(error: HostedHttpError) -> CodeSandboxError {
    tracing::warn!(error = %error, "opensandbox call failed");
    CodeSandboxError::Unavailable
}

fn status_failure(reply: &HttpReply) -> CodeSandboxError {
    if reply.status >= 500 {
        CodeSandboxError::Unavailable
    } else {
        CodeSandboxError::Rejected(format!("opensandbox answered {}", reply.status))
    }
}

fn state_of(data: &Value) -> Option<&str> {
    data.get("status")
        .and_then(|s| s.get("state"))
        .and_then(Value::as_str)
}

impl OpenSandboxBackend {
    pub fn new(cfg: OpenSandboxConfig) -> OpenSandboxBackend {
        let http = HostedHttp::new(
            Duration::from_secs(cfg.request_timeout_secs.max(1)),
            cfg.allow_plain_http,
        );
        OpenSandboxBackend { cfg, http }
    }

    fn url(&self, path: &str) -> Result<Url, CodeSandboxError> {
        Url::parse(&format!(
            "{}/{path}",
            self.cfg.api_base.trim_end_matches('/')
        ))
        .map_err(|_| CodeSandboxError::Unavailable)
    }

    fn lifecycle_headers(&self) -> Vec<(&str, &str)> {
        let mut headers = vec![("Content-Type", "application/json")];
        if let Some(key) = &self.cfg.api_key {
            headers.push(("OPEN-SANDBOX-API-KEY", key.expose()));
        }
        headers
    }

    async fn get_json(&self, path: &str) -> Result<(u16, Value), CodeSandboxError> {
        let reply = self
            .http
            .request(
                Method::GET,
                &self.url(path)?,
                &self.lifecycle_headers(),
                None,
                BODY_SLACK,
            )
            .await
            .map_err(failure)?;
        let value = serde_json::from_slice(&reply.body).unwrap_or(Value::Null);
        Ok((reply.status, value))
    }

    async fn wait_running(&self, id: &str) -> Result<(), CodeSandboxError> {
        let deadline =
            tokio::time::Instant::now() + Duration::from_secs(self.cfg.ready_timeout_secs);
        let poll = Duration::from_millis(self.cfg.poll_interval_ms.max(10));
        loop {
            let (status, data) = self.get_json(&format!("sandboxes/{id}")).await?;
            if !(200..300).contains(&status) {
                return Err(CodeSandboxError::Unavailable);
            }
            match state_of(&data) {
                Some("Running") => return Ok(()),
                Some("Failed" | "Stopping" | "Terminated") => {
                    return Err(CodeSandboxError::Unavailable);
                }
                _ => {}
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(CodeSandboxError::Unavailable);
            }
            tokio::time::sleep(poll).await;
        }
    }

    async fn wait_endpoint(
        &self,
        id: &str,
    ) -> Result<(String, Vec<(String, SecretValue)>), CodeSandboxError> {
        let deadline =
            tokio::time::Instant::now() + Duration::from_secs(self.cfg.ready_timeout_secs);
        let poll = Duration::from_millis(self.cfg.poll_interval_ms.max(10));
        loop {
            let (status, data) = self
                .get_json(&format!(
                    "sandboxes/{id}/endpoints/{EXECD_PORT}?use_server_proxy=false"
                ))
                .await?;
            if (200..300).contains(&status)
                && let Some(endpoint) = data
                    .get("endpoint")
                    .and_then(Value::as_str)
                    .filter(|e| !e.is_empty())
            {
                let headers = data
                    .get("headers")
                    .and_then(Value::as_object)
                    .map(|map| {
                        map.iter()
                            .filter_map(|(k, v)| {
                                v.as_str().map(|v| (k.clone(), SecretValue::new(v)))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                return Ok((endpoint.to_owned(), headers));
            }
            if status != 404 && !(200..300).contains(&status) {
                return Err(CodeSandboxError::Unavailable);
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(CodeSandboxError::Unavailable);
            }
            tokio::time::sleep(poll).await;
        }
    }

    fn endpoint_base(&self, endpoint: &str) -> String {
        let endpoint = endpoint.trim_end_matches('/');
        if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
            return endpoint.to_owned();
        }
        let scheme = self
            .cfg
            .api_base
            .split_once("://")
            .map_or("http", |(scheme, _)| scheme);
        format!("{scheme}://{endpoint}")
    }
}

#[async_trait]
impl CodeSandbox for OpenSandboxBackend {
    fn name(&self) -> &'static str {
        "opensandbox"
    }

    async fn create(&self, spec: &CodeSandboxSpec) -> Result<SandboxHandle, CodeSandboxError> {
        if !spec.files.is_empty() {
            return Err(CodeSandboxError::Unsupported(
                "opensandbox sandboxes take no mounted files".to_owned(),
            ));
        }
        let mut body = json!({
            "image": {"uri": spec.template.clone().unwrap_or_else(|| self.cfg.template.clone())},
            "entrypoint": self.cfg.entrypoint,
            "timeout": spec.timeout.as_secs().max(1),
            "resourceLimits": {"cpu": self.cfg.cpu, "memory": self.cfg.memory},
        });
        if let (false, Some(fields)) = (spec.allow_network, body.as_object_mut()) {
            fields.insert(
                "networkPolicy".to_owned(),
                json!({"defaultAction": "deny", "egress": []}),
            );
        }
        let reply = self
            .http
            .request(
                Method::POST,
                &self.url("sandboxes")?,
                &self.lifecycle_headers(),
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
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| valid_sandbox_id(id))
            .ok_or(CodeSandboxError::Unavailable)?
            .to_owned();
        let ready = async {
            if state_of(&data) != Some("Running") {
                self.wait_running(&id).await?;
            }
            self.wait_endpoint(&id).await
        }
        .await;
        match ready {
            Ok((endpoint, access)) => Ok(SandboxHandle {
                id,
                endpoint: Some(self.endpoint_base(&endpoint)),
                access,
            }),
            Err(error) => {
                let handle = SandboxHandle {
                    id,
                    endpoint: None,
                    access: Vec::new(),
                };
                if self.delete(&handle).await.is_err() {
                    tracing::warn!("could not delete an opensandbox that never became ready");
                }
                Err(error)
            }
        }
    }

    async fn run(
        &self,
        handle: &SandboxHandle,
        run: &CodeRun,
    ) -> Result<CodeOutput, CodeSandboxError> {
        let base = handle
            .endpoint
            .as_deref()
            .ok_or(CodeSandboxError::Unavailable)?;
        let url = Url::parse(&format!("{base}/code")).map_err(|_| CodeSandboxError::Unavailable)?;
        let mut headers: Vec<(&str, &str)> = vec![
            ("Content-Type", "application/json"),
            ("Accept", "text/event-stream"),
            ("Cache-Control", "no-cache"),
        ];
        headers.extend(
            handle
                .access
                .iter()
                .map(|(name, value)| (name.as_str(), value.expose())),
        );
        let body = json!({"code": run.code, "context": {"language": run.language}});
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
                &self.url(&format!("sandboxes/{}", handle.id))?,
                &self.lifecycle_headers(),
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
