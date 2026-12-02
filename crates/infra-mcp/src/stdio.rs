//! Stdio upstreams (design §8.10.13, §8.10.15). The gateway never starts a process: it asks the
//! sandbox runner for an instance, sealed secrets travel in a one-use envelope, and MCP runs over
//! the runner's bridge. A runner that is not deployed or cannot be reached is `RunnerUnavailable`,
//! never replaced by in-process execution.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::{McpServerDef, UpstreamTransport};
use litellm_domain::mcp::session::UpstreamRef;
use litellm_domain::sandbox::spec::{InstanceKey, env_fingerprint};
use litellm_ports::mcp::{
    CallContext, ConnectError, ItemPage, ResolvedCredential, SessionEndHook, StdioInputError,
    StdioInputs, StdioLaunch, ToolPage, ToolResume, UpstreamClient, UpstreamConnector,
    UpstreamError,
};
use litellm_ports::sandbox::{
    BridgeTransport, EnsureRequest, EnvelopeSealer, Purpose, RunnerError, SandboxRunner,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::connector::with_resume;

const CLIENT_NAME: &str = "litellm-gateway";
const PROTOCOL_VERSION: &str = "2025-06-18";
const SESSION_EXISTS: &str = "session_exists";
const NOT_FOUND: &str = "not_found";

#[derive(Debug, Clone)]
pub struct StdioConnectorConfig {
    pub fingerprint_key: [u8; 32],
    pub request_timeout: Duration,
    pub max_pooled: u64,
    pub idle_ttl: Duration,
}

pub struct StdioUpstreamConnector<R> {
    runner: Arc<R>,
    inputs: Arc<dyn StdioInputs>,
    cfg: StdioConnectorConfig,
    pool: moka::future::Cache<InstanceKey, Arc<StdioClient<R>>>,
}

impl<R> StdioUpstreamConnector<R>
where
    R: SandboxRunner + BridgeTransport + EnvelopeSealer + 'static,
{
    pub fn new(
        runner: Arc<R>,
        inputs: Arc<dyn StdioInputs>,
        cfg: StdioConnectorConfig,
    ) -> StdioUpstreamConnector<R> {
        let pool = moka::future::Cache::builder()
            .max_capacity(cfg.max_pooled)
            .time_to_idle(cfg.idle_ttl)
            .build();
        StdioUpstreamConnector {
            runner,
            inputs,
            cfg,
            pool,
        }
    }

    async fn connect_inner(
        &self,
        server: &McpServerDef,
        cred: &ResolvedCredential,
        ctx: &CallContext,
    ) -> Result<Arc<dyn UpstreamClient>, ConnectError> {
        let launch = self
            .inputs
            .resolve(server, cred, ctx)
            .await
            .map_err(input_failure)?;
        if launch
            .env
            .iter()
            .any(|(name, value)| name.contains('\0') || value.expose().contains('\0'))
        {
            return Err(ConnectError::Protocol(
                "an environment value contains NUL".to_owned(),
            ));
        }
        let key = InstanceKey {
            server: launch.server,
            spec_version: launch.spec.version,
            isolation_key: launch.isolation_key.clone(),
            env_fingerprint: env_fingerprint(&launch.env, &self.cfg.fingerprint_key),
        };
        for _ in 0..2 {
            let client = self
                .pool
                .try_get_with(key.clone(), self.open(&key, &launch, ctx))
                .await
                .map_err(|e| (*e).clone())?;
            if !client.is_dead() {
                return Ok(client);
            }
            self.pool.invalidate(&key).await;
        }
        Err(ConnectError::Unavailable)
    }

    async fn open(
        &self,
        key: &InstanceKey,
        launch: &StdioLaunch,
        ctx: &CallContext,
    ) -> Result<Arc<StdioClient<R>>, ConnectError> {
        tokio::time::timeout(ctx.deadline, self.start(key, launch))
            .await
            .map_err(|_| ConnectError::Timeout)?
    }

    async fn ensure(
        &self,
        key: &InstanceKey,
        launch: &StdioLaunch,
    ) -> Result<InstanceId, ConnectError> {
        let secrets = self.runner.seal(key, &launch.env).map_err(runner_failure)?;
        let ensured = self
            .runner
            .ensure(&EnsureRequest {
                key: key.clone(),
                spec: launch.spec,
                secrets,
                org: launch.org,
                purpose: Purpose::ToolCall,
            })
            .await
            .map_err(runner_failure)?;
        Ok(ensured.instance_id)
    }

    async fn start(
        &self,
        key: &InstanceKey,
        launch: &StdioLaunch,
    ) -> Result<Arc<StdioClient<R>>, ConnectError> {
        let mut instance = self.ensure(key, launch).await?;
        let mut retried = false;
        loop {
            match self.initialize(&instance).await {
                Ok(session) => {
                    return Ok(Arc::new(StdioClient {
                        runner: Arc::clone(&self.runner),
                        instance,
                        session,
                        next_id: AtomicU64::new(2),
                        timeout: self.cfg.request_timeout,
                        dead: AtomicBool::new(false),
                    }));
                }
                Err(RunnerError::Rejected(code)) if code == SESSION_EXISTS && !retried => {
                    retried = true;
                    self.runner
                        .delete_instance(&instance)
                        .await
                        .map_err(runner_failure)?;
                    instance = self.ensure(key, launch).await?;
                }
                Err(error) => return Err(runner_failure(error)),
            }
        }
    }

    async fn initialize(&self, instance: &InstanceId) -> Result<String, RunnerError> {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": CLIENT_NAME, "version": env!("CARGO_PKG_VERSION")},
            },
        });
        let reply = self
            .runner
            .post(instance, None, to_bytes(&request)?)
            .await?;
        let session = reply
            .session
            .ok_or_else(|| RunnerError::Rejected("no_session".to_owned()))?;
        let answer: Value = serde_json::from_slice(&reply.body)
            .map_err(|_| RunnerError::Rejected("bad_initialize_reply".to_owned()))?;
        if answer.get("result").is_none() {
            return Err(RunnerError::Rejected("initialize_refused".to_owned()));
        }
        let initialized = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        self.runner
            .post(instance, Some(&session), to_bytes(&initialized)?)
            .await?;
        Ok(session)
    }
}

impl<R> UpstreamConnector for StdioUpstreamConnector<R>
where
    R: SandboxRunner + BridgeTransport + EnvelopeSealer + 'static,
{
    fn connect<'a>(
        &'a self,
        server: &'a McpServerDef,
        cred: &'a ResolvedCredential,
        _session: Option<&'a UpstreamRef>,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>> {
        Box::pin(self.connect_inner(server, cred, ctx))
    }
}

impl<R> SessionEndHook for StdioUpstreamConnector<R>
where
    R: SandboxRunner + BridgeTransport + EnvelopeSealer + 'static,
{
    fn session_ended<'a>(&'a self, session_id: &'a str) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let isolation = format!("session:{session_id}");
            let ended: Vec<_> = self
                .pool
                .iter()
                .filter(|(key, _)| key.isolation_key == isolation)
                .map(|(key, client)| ((*key).clone(), client))
                .collect();
            for (key, client) in ended {
                self.pool.invalidate(&key).await;
                if let Err(error) = client.end().await {
                    tracing::warn!(%error, "ending a per-session stdio instance failed");
                }
            }
        })
    }
}

/// Routes a server to the connector of its transport. Without a stdio connector, a stdio server
/// is unavailable: the gateway process runs nothing itself.
pub struct RoutedConnector<H> {
    remote: H,
    stdio: Option<Arc<dyn UpstreamConnector>>,
    openapi: Option<Arc<dyn UpstreamConnector>>,
}

impl<H: UpstreamConnector> RoutedConnector<H> {
    pub fn new(remote: H, stdio: Option<Arc<dyn UpstreamConnector>>) -> RoutedConnector<H> {
        RoutedConnector {
            remote,
            stdio,
            openapi: None,
        }
    }

    /// Serves spec-backed servers with `openapi`; without it they are unavailable.
    pub fn with_openapi(mut self, openapi: Arc<dyn UpstreamConnector>) -> RoutedConnector<H> {
        self.openapi = Some(openapi);
        self
    }

    pub fn transport_available(&self, server: &McpServerDef) -> bool {
        match server.transport {
            UpstreamTransport::Stdio => self.stdio.is_some(),
            UpstreamTransport::Openapi => self.openapi.is_some(),
            UpstreamTransport::Http | UpstreamTransport::Sse => true,
        }
    }
}

impl<H: UpstreamConnector> UpstreamConnector for RoutedConnector<H> {
    fn connect<'a>(
        &'a self,
        server: &'a McpServerDef,
        cred: &'a ResolvedCredential,
        session: Option<&'a UpstreamRef>,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>> {
        match (server.transport, &self.stdio, &self.openapi) {
            (UpstreamTransport::Stdio, Some(stdio), _) => stdio.connect(server, cred, session, ctx),
            (UpstreamTransport::Stdio, None, _) => {
                Box::pin(async { Err(ConnectError::RunnerUnavailable) })
            }
            (UpstreamTransport::Openapi, _, Some(openapi)) => {
                openapi.connect(server, cred, session, ctx)
            }
            (UpstreamTransport::Openapi, _, None) => {
                Box::pin(async { Err(ConnectError::Unavailable) })
            }
            _ => self.remote.connect(server, cred, session, ctx),
        }
    }
}

struct StdioClient<R> {
    runner: Arc<R>,
    instance: InstanceId,
    session: String,
    next_id: AtomicU64,
    timeout: Duration,
    dead: AtomicBool,
}

fn to_bytes(value: &Value) -> Result<Vec<u8>, RunnerError> {
    serde_json::to_vec(value).map_err(|_| RunnerError::Rejected("body_invalid".to_owned()))
}

fn input_failure(error: StdioInputError) -> ConnectError {
    match error {
        StdioInputError::Missing => ConnectError::AuthRejected,
        StdioInputError::Invalid => ConnectError::Protocol("invalid stdio input".to_owned()),
        StdioInputError::Unavailable => ConnectError::Unavailable,
    }
}

fn runner_failure(error: RunnerError) -> ConnectError {
    match error {
        RunnerError::Unavailable => ConnectError::RunnerUnavailable,
        RunnerError::QuotaExceeded { retry_after } => ConnectError::RunnerBusy { retry_after },
        RunnerError::Rejected(code) => {
            tracing::warn!(%code, "the sandbox runner refused a stdio request");
            ConnectError::Protocol("the sandbox runner refused the request".to_owned())
        }
    }
}

impl<R: BridgeTransport> StdioClient<R> {
    fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Acquire)
    }

    fn upstream_failure(&self, error: RunnerError) -> UpstreamError {
        match error {
            RunnerError::Unavailable | RunnerError::QuotaExceeded { .. } => {
                self.dead.store(true, Ordering::Release);
                UpstreamError::Unavailable
            }
            RunnerError::Rejected(code) if code == NOT_FOUND => {
                self.dead.store(true, Ordering::Release);
                UpstreamError::SessionExpired
            }
            RunnerError::Rejected(code) => UpstreamError::Protocol(code),
        }
    }

    async fn post(&self, message: &Value) -> Result<Vec<u8>, UpstreamError> {
        let body = to_bytes(message).map_err(|e| self.upstream_failure(e))?;
        let reply = tokio::time::timeout(
            self.timeout,
            self.runner.post(&self.instance, Some(&self.session), body),
        )
        .await
        .map_err(|_| UpstreamError::Timeout)?
        .map_err(|e| self.upstream_failure(e))?;
        Ok(reply.body)
    }

    async fn rpc(
        &self,
        method: &str,
        params: Value,
        cancel: &CancellationToken,
    ) -> Result<Value, UpstreamError> {
        let id = self.next_id.fetch_add(1, Ordering::AcqRel);
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let body = tokio::select! {
            () = cancel.cancelled() => return Err(UpstreamError::Cancelled),
            body = self.post(&message) => body?,
        };
        let mut answer: Value = serde_json::from_slice(&body)
            .map_err(|_| UpstreamError::Protocol("unreadable upstream reply".to_owned()))?;
        if let Some(error) = answer.get("error") {
            return Err(UpstreamError::Rpc {
                code: error.get("code").and_then(Value::as_i64).unwrap_or(-32603),
                message: error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                data: error.get("data").cloned(),
            });
        }
        answer
            .get_mut("result")
            .map(Value::take)
            .ok_or_else(|| UpstreamError::Protocol("upstream reply has no result".to_owned()))
    }

    async fn end(&self) -> Result<(), RunnerError> {
        self.dead.store(true, Ordering::Release);
        self.runner.end_session(&self.instance, &self.session).await
    }
}

fn next_cursor(value: &Value) -> Option<String> {
    value
        .get("nextCursor")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn items_of(value: &Value, key: &str) -> Vec<Value> {
    value
        .get(key)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

fn named(name: &str, arguments: Option<Value>) -> Value {
    match arguments {
        Some(arguments) => json!({ "name": name, "arguments": arguments }),
        None => json!({ "name": name }),
    }
}

fn tool_of(value: &Value) -> Option<ToolDef> {
    Some(ToolDef {
        name: value.get("name")?.as_str()?.to_owned(),
        description: value
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_owned),
        input_schema: value.get("inputSchema").cloned().unwrap_or(Value::Null),
    })
}

fn arguments_object(arguments: Option<Value>) -> Result<Option<Value>, UpstreamError> {
    match arguments {
        None => Ok(None),
        Some(value @ Value::Object(_)) => Ok(Some(value)),
        Some(_) => Err(UpstreamError::Protocol(
            "arguments must be an object".to_owned(),
        )),
    }
}

impl<R: BridgeTransport + 'static> UpstreamClient for StdioClient<R> {
    fn session_id(&self) -> Option<String> {
        Some(self.session.clone())
    }

    fn list_tools<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ToolPage, UpstreamError>> {
        Box::pin(async move {
            let value = self
                .rpc("tools/list", json!({ "cursor": cursor }), cancel)
                .await?;
            Ok(ToolPage {
                tools: items_of(&value, "tools")
                    .iter()
                    .filter_map(tool_of)
                    .collect(),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn call_tool<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        resume: Option<&'a ToolResume>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async move {
            let params = with_resume(named(name, arguments_object(arguments)?), resume);
            self.rpc("tools/call", params, cancel).await
        })
    }

    fn list_prompts<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let value = self
                .rpc("prompts/list", json!({ "cursor": cursor }), cancel)
                .await?;
            Ok(ItemPage {
                items: items_of(&value, "prompts"),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn get_prompt<'a>(
        &'a self,
        name: &'a str,
        arguments: Option<Value>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async move {
            let params = named(name, arguments_object(arguments)?);
            self.rpc("prompts/get", params, cancel).await
        })
    }

    fn list_resources<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let value = self
                .rpc("resources/list", json!({ "cursor": cursor }), cancel)
                .await?;
            Ok(ItemPage {
                items: items_of(&value, "resources"),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn list_resource_templates<'a>(
        &'a self,
        cursor: Option<&'a str>,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let value = self
                .rpc(
                    "resources/templates/list",
                    json!({ "cursor": cursor }),
                    cancel,
                )
                .await?;
            Ok(ItemPage {
                items: items_of(&value, "resourceTemplates"),
                next_cursor: next_cursor(&value),
            })
        })
    }

    fn read_resource<'a>(
        &'a self,
        uri: &'a str,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        Box::pin(async move {
            self.rpc("resources/read", json!({ "uri": uri }), cancel)
                .await
        })
    }

    fn subscribe<'a>(
        &'a self,
        uri: &'a str,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async move {
            self.rpc("resources/subscribe", json!({ "uri": uri }), cancel)
                .await
                .map(|_| ())
        })
    }

    fn cancel<'a>(&'a self, request_id: &'a str) -> BoxFuture<'a, Result<(), UpstreamError>> {
        Box::pin(async move {
            let id = request_id
                .parse::<i64>()
                .map_or_else(|_| json!(request_id), |n| json!(n));
            let message = json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": id},
            });
            self.post(&message).await.map(|_| ())
        })
    }
}
