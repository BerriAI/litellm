//! The gateway side of stdio servers (plan P7 Task 36): the connector asks a real runner for
//! instances through the real mTLS client, secrets travel sealed, and MCP runs over the bridge.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{McpServerId, McpStdioSpecId, OrgId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::stdio::{EnvItem, Isolation};
use litellm_domain::mcp::variable::VarScope;
use litellm_domain::sandbox::instance::InstanceState;
use litellm_domain::sandbox::wire::WireSpec;
use litellm_infra_mcp::{RoutedConnector, StdioConnectorConfig, StdioUpstreamConnector};
use litellm_ports::mcp::{
    CallContext, CallerScope, ConnectError, CredentialSource, OutboundHeaders, ResolvedCredential,
    SessionEndHook, StdioInputError, StdioInputs, StdioLaunch, UpstreamClient, UpstreamConnector,
};
use litellm_ports::sandbox::SpecRef;
use litellm_test_suite::runner_harness::{RigOptions, RunnerRig, fixture_spec};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::backends::client_for;

pub(crate) struct Inputs {
    server: McpServerId,
    spec: SpecRef,
    org: OrgId,
    env_name: &'static str,
}

impl StdioInputs for Inputs {
    fn resolve<'a>(
        &'a self,
        _server: &'a McpServerDef,
        _cred: &'a ResolvedCredential,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<StdioLaunch, StdioInputError>> {
        Box::pin(async move {
            let principal = ctx.principal_ref.clone().unwrap_or_default();
            let (isolation_key, secret) = principal
                .split_once('|')
                .map(|(isolation, secret)| (isolation.to_owned(), secret.to_owned()))
                .ok_or(StdioInputError::Missing)?;
            Ok(StdioLaunch {
                server: self.server,
                spec: self.spec,
                org: self.org,
                isolation_key,
                env: vec![(self.env_name.to_owned(), SecretValue::new(secret))],
            })
        })
    }
}

pub(crate) fn spec_with_token(isolation: Isolation) -> WireSpec {
    let mut spec = fixture_spec(isolation, &[], Vec::new());
    spec.env = vec![EnvItem::Variable {
        name: "TOKEN".to_owned(),
        variable: "MY_TOKEN".to_owned(),
    }];
    let scope = if isolation == Isolation::Shared {
        VarScope::Global
    } else {
        VarScope::User
    };
    WireSpec::from_spec(&spec, &BTreeMap::from([("MY_TOKEN".to_owned(), scope)]))
}

pub(crate) fn server() -> McpServerDef {
    McpServerDef {
        owner_org: None,
        name: "fixture".to_owned(),
        alias: None,
        short_prefix: None,
        transport: UpstreamTransport::Stdio,
        url: None,
        protocol: ProtocolPin::Auto,
        stdio_spec: Some(McpStdioSpecId::new(Ulid::new())),
        openapi_spec: None,
        auth: UpstreamAuth::None,
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

pub(crate) fn cred() -> ResolvedCredential {
    ResolvedCredential {
        headers: OutboundHeaders::default(),
        kind: CredentialSource::None,
        signer: None,
    }
}

pub(crate) fn ctx(principal: &str) -> CallContext {
    CallContext {
        request_id: "r1".to_owned(),
        principal_ref: Some(principal.to_owned()),
        deadline: Duration::from_secs(20),
        cancel: CancellationToken::new(),
        caller: CallerScope::default(),
        server_requests: None,
    }
}

fn config() -> StdioConnectorConfig {
    StdioConnectorConfig {
        fingerprint_key: [9; 32],
        request_timeout: Duration::from_secs(20),
        max_pooled: 64,
        idle_ttl: Duration::from_secs(300),
    }
}

pub(crate) fn inputs(rig: &RunnerRig) -> Arc<Inputs> {
    Arc::new(Inputs {
        server: McpServerId::new(Ulid::new()),
        spec: SpecRef {
            spec_id: McpStdioSpecId::new(Ulid::new()),
            version: 1,
        },
        org: rig.org,
        env_name: "TOKEN",
    })
}


/// Inputs of a shared server: one process for every caller, whatever principal the call carries.
pub(crate) struct SharedInputs(Inputs);

impl StdioInputs for SharedInputs {
    fn resolve<'a>(
        &'a self,
        _server: &'a McpServerDef,
        _cred: &'a ResolvedCredential,
        _ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<StdioLaunch, StdioInputError>> {
        Box::pin(async move {
            Ok(StdioLaunch {
                server: self.0.server,
                spec: self.0.spec,
                org: self.0.org,
                isolation_key: "shared".to_owned(),
                env: vec![(self.0.env_name.to_owned(), SecretValue::new("s3cret"))],
            })
        })
    }
}

/// The stdio connector of a shared server on `rig`, for a caller that is not this module's: the
/// call pipeline sets its own principal, which `Inputs` would have to parse.
pub(crate) fn shared_connector(
    rig: &RunnerRig,
) -> StdioUpstreamConnector<litellm_infra_sandbox_client::client::SandboxClient> {
    let shared = SharedInputs(Inputs {
        server: McpServerId::new(Ulid::new()),
        spec: SpecRef {
            spec_id: McpStdioSpecId::new(Ulid::new()),
            version: 1,
        },
        org: rig.org,
        env_name: "TOKEN",
    });
    StdioUpstreamConnector::new(
        Arc::new(client_for(
            rig,
            &rig.base,
            spec_with_token(Isolation::Shared),
        )),
        Arc::new(shared),
        config(),
    )
}

pub(crate) fn connector(
    rig: &RunnerRig,
    base: &str,
    inputs: Arc<Inputs>,
    spec: WireSpec,
) -> StdioUpstreamConnector<litellm_infra_sandbox_client::client::SandboxClient> {
    StdioUpstreamConnector::new(Arc::new(client_for(rig, base, spec)), inputs, config())
}

pub(crate) async fn env_of(client: &dyn UpstreamClient) -> Value {
    let reply = client
        .call_tool("dump_env", None, None, &CancellationToken::new())
        .await
        .unwrap();
    let text = reply["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(text).unwrap()
}

pub(crate) async fn live_count(rig: &RunnerRig) -> usize {
    rig.handle
        .as_ref()
        .unwrap()
        .manager()
        .registry()
        .list(None)
        .await
        .unwrap()
        .len()
}

#[tokio::test(flavor = "multi_thread")]
async fn stdio_server_through_gateway_lists_and_calls_tools_and_reuses_the_session() {
    let rig = RunnerRig::start("gw_stdio_roundtrip", RigOptions::default())
        .await
        .unwrap();
    let wire = spec_with_token(Isolation::Shared);
    let gateway = connector(&rig, &rig.base, inputs(&rig), wire);
    let (server, cred, ctx) = (server(), cred(), ctx("shared|s3cret"));
    let first = gateway.connect(&server, &cred, None, &ctx).await.unwrap();
    let tools = first
        .list_tools(None, &CancellationToken::new())
        .await
        .unwrap();
    assert!(tools.tools.iter().any(|tool| tool.name == "echo"));
    let echoed = first
        .call_tool(
            "echo",
            Some(json!({"text": "hello"})),
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(echoed["content"][0]["text"], "hello");
    let second = gateway.connect(&server, &cred, None, &ctx).await.unwrap();
    assert_eq!(first.session_id(), second.session_id());
    assert_eq!(live_count(&rig).await, 1);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn per_user_secret_never_reaches_another_users_process() {
    let rig = RunnerRig::start("gw_stdio_users", RigOptions::default())
        .await
        .unwrap();
    let wire = spec_with_token(Isolation::PerUser);
    let gateway = connector(&rig, &rig.base, inputs(&rig), wire);
    let (server, cred) = (server(), cred());
    let alice = gateway
        .connect(&server, &cred, None, &ctx("user:alice|alice-secret"))
        .await
        .unwrap();
    let bob = gateway
        .connect(&server, &cred, None, &ctx("user:bob|bob-secret"))
        .await
        .unwrap();
    let alice_env = env_of(alice.as_ref()).await;
    let bob_env = env_of(bob.as_ref()).await;
    assert_eq!(alice_env["TOKEN"], "alice-secret");
    assert_eq!(bob_env["TOKEN"], "bob-secret");
    assert!(!alice_env.to_string().contains("bob-secret"));
    assert!(!bob_env.to_string().contains("alice-secret"));
    assert_ne!(alice.session_id(), bob.session_id());
    assert_eq!(live_count(&rig).await, 2);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_changed_secret_starts_a_new_instance() {
    let rig = RunnerRig::start("gw_stdio_rotate", RigOptions::default())
        .await
        .unwrap();
    let wire = spec_with_token(Isolation::PerUser);
    let gateway = connector(&rig, &rig.base, inputs(&rig), wire);
    let (server, cred) = (server(), cred());
    let before = gateway
        .connect(&server, &cred, None, &ctx("user:alice|old"))
        .await
        .unwrap();
    let after = gateway
        .connect(&server, &cred, None, &ctx("user:alice|new"))
        .await
        .unwrap();
    assert_eq!(env_of(before.as_ref()).await["TOKEN"], "old");
    assert_eq!(env_of(after.as_ref()).await["TOKEN"], "new");
    assert_eq!(live_count(&rig).await, 2);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn environment_value_with_nul_is_rejected_before_the_runner() {
    let rig = RunnerRig::start("gw_stdio_nul", RigOptions::default())
        .await
        .unwrap();
    let wire = spec_with_token(Isolation::Shared);
    let gateway = connector(&rig, &rig.base, inputs(&rig), wire);
    let result = gateway
        .connect(&server(), &cred(), None, &ctx("shared|bad\0value"))
        .await;
    assert!(matches!(result, Err(ConnectError::Protocol(_))));
    assert_eq!(live_count(&rig).await, 0);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn runner_down_is_unavailable_and_a_missing_runner_never_runs_in_process() {
    let rig = RunnerRig::start("gw_stdio_down", RigOptions::default())
        .await
        .unwrap();
    let wire = spec_with_token(Isolation::Shared);
    let down = connector(&rig, "https://127.0.0.1:9", inputs(&rig), wire);
    let result = down
        .connect(&server(), &cred(), None, &ctx("shared|s"))
        .await;
    assert!(matches!(result, Err(ConnectError::RunnerUnavailable)));

    struct Never;
    impl UpstreamConnector for Never {
        fn connect<'a>(
            &'a self,
            _: &'a McpServerDef,
            _: &'a ResolvedCredential,
            _: Option<&'a litellm_domain::mcp::session::UpstreamRef>,
            _: &'a CallContext,
        ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>> {
            Box::pin(async { Err(ConnectError::Unavailable) })
        }
    }
    let routed = RoutedConnector::new(Never, None);
    let stdio = server();
    assert!(!routed.transport_available(&stdio));
    let refused = routed
        .connect(&stdio, &cred(), None, &ctx("shared|s"))
        .await;
    assert!(matches!(refused, Err(ConnectError::RunnerUnavailable)));
    let http = McpServerDef {
        transport: UpstreamTransport::Http,
        ..server()
    };
    assert!(routed.transport_available(&http));
    let remote = routed.connect(&http, &cred(), None, &ctx("shared|s")).await;
    assert!(matches!(remote, Err(ConnectError::Unavailable)));
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn quota_429_maps_to_runner_busy_with_retry_after() {
    let rig = RunnerRig::start(
        "gw_stdio_quota",
        RigOptions {
            per_org: 1,
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let wire = spec_with_token(Isolation::PerUser);
    let gateway = connector(&rig, &rig.base, inputs(&rig), wire);
    let (server, cred) = (server(), cred());
    gateway
        .connect(&server, &cred, None, &ctx("user:alice|a"))
        .await
        .unwrap();
    let busy = gateway
        .connect(&server, &cred, None, &ctx("user:bob|b"))
        .await;
    match busy {
        Err(ConnectError::RunnerBusy { retry_after }) => {
            assert_eq!(retry_after, Duration::from_secs(7));
        }
        other => panic!("expected a quota refusal, got {:?}", other.map(|_| ())),
    }
    rig.stop().await;
}

async fn wait_gone(rig: &RunnerRig, secs: u64) -> bool {
    let registry = rig.handle.as_ref().unwrap().manager().registry();
    for _ in 0..secs * 10 {
        let rows = registry.list(None).await.unwrap();
        if rows.iter().all(|row| row.state == InstanceState::Gone) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

#[tokio::test(flavor = "multi_thread")]
async fn per_session_instance_is_deleted_when_the_gateway_session_ends() {
    let rig = RunnerRig::start("gw_stdio_session_end", RigOptions::default())
        .await
        .unwrap();
    let wire = spec_with_token(Isolation::PerSession);
    let gateway = connector(&rig, &rig.base, inputs(&rig), wire);
    let (server, cred) = (server(), cred());
    let client = gateway
        .connect(&server, &cred, None, &ctx("session:abc|s"))
        .await
        .unwrap();
    assert_eq!(live_count(&rig).await, 1);
    gateway.session_ended("other").await;
    assert!(
        !wait_gone(&rig, 2).await,
        "another session's end must not recycle it"
    );
    gateway.session_ended("abc").await;
    assert!(wait_gone(&rig, 15).await);
    let after = client
        .call_tool(
            "echo",
            Some(json!({"text": "x"})),
            None,
            &CancellationToken::new(),
        )
        .await;
    assert!(after.is_err());
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn restarted_gateway_recovers_an_instance_that_still_holds_a_session() {
    let rig = RunnerRig::start("gw_stdio_restart", RigOptions::default())
        .await
        .unwrap();
    let shared_inputs = inputs(&rig);
    let wire = spec_with_token(Isolation::Shared);
    let before = connector(&rig, &rig.base, Arc::clone(&shared_inputs), wire.clone());
    let (server, cred, ctx) = (server(), cred(), ctx("shared|s"));
    let first = before.connect(&server, &cred, None, &ctx).await.unwrap();
    let after = connector(&rig, &rig.base, shared_inputs, wire);
    let second = after.connect(&server, &cred, None, &ctx).await.unwrap();
    assert_ne!(first.session_id(), second.session_id());
    let echoed = second
        .call_tool(
            "echo",
            Some(json!({"text": "again"})),
            None,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(echoed["content"][0]["text"], "again");
    rig.stop().await;
}
