//! The MCP gateway's guardrails over the real snapshot and resolver (plan Task 61; design §8.10.8,
//! §8.20.2): which instances check a tool call in each mode, what a block, an edit and a flag do
//! to the arguments and the result, and that every failure refuses.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use http::HeaderMap;
use litellm_app::guardrails::binder::NoModelCalls;
use litellm_app::guardrails::mcp_hooks::GuardrailMcpHooks;
use litellm_app::mcp::{
    DuringVerdict, FrozenMcpHooks, HookCall, McpCallHooks, McpPrincipal, PostVerdict, PreVerdict,
    ScanUnavailable,
};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, McpPayload};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, GuardrailEdits, TextEdit, Verdict,
};
use litellm_domain::ids::{GuardrailId, McpServerId};
use litellm_domain::mcp::filter::ScanVerdict;
use litellm_domain::mcp::permission::Effective;
use litellm_domain::mcp::pin::ToolDef;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::guardrail::{
    Capabilities, GuardrailCx, GuardrailDriver, Metering, ModeSet, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use serde_json::{Map, Value, json};
use ulid::Ulid;

use super::binder::{publish_all, wire_with};
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::Rig;
use crate::support::bounded;

const MCP_MODES: [&str; 3] = ["pre_mcp_call", "during_mcp_call", "post_mcp_call"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    Markers,
    AlwaysFlag,
}

#[derive(Debug, Clone)]
struct Seen {
    mode: Mode,
    direction: Direction,
    server: String,
    tool: String,
    payload: Option<McpPayload>,
    texts: Vec<(String, String)>,
}

struct McpProbe {
    name: &'static str,
    style: Style,
    metered: bool,
    seen: Mutex<Vec<Seen>>,
}

impl McpProbe {
    fn new(name: &'static str, style: Style) -> Arc<McpProbe> {
        Arc::new(McpProbe {
            name,
            style,
            metered: false,
            seen: Mutex::new(Vec::new()),
        })
    }

    fn metered(name: &'static str) -> Arc<McpProbe> {
        Arc::new(McpProbe {
            name,
            style: Style::Markers,
            metered: true,
            seen: Mutex::new(Vec::new()),
        })
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

struct Handle(Arc<McpProbe>);

impl GuardrailDriver for Handle {
    fn name(&self) -> &'static str {
        self.0.name
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[
            Mode::PreMcpCall,
            Mode::DuringMcpCall,
            Mode::PostMcpCall,
            Mode::PreCall,
        ])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> Option<Metering> {
        self.0.metered.then(|| Metering {
            provider: "gateway".to_owned(),
            model: "model_call".to_owned(),
            units: Vec::new(),
            in_spend: true,
            free_on_failure: false,
            unit_prices: Default::default(),
        })
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.0
                .seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Seen {
                    mode: cx.mode,
                    direction: cx.input.direction,
                    server: cx
                        .input
                        .mcp
                        .as_ref()
                        .map(|call| call.server.clone())
                        .unwrap_or_default(),
                    tool: cx
                        .input
                        .mcp
                        .as_ref()
                        .map(|call| call.tool.clone())
                        .unwrap_or_default(),
                    payload: cx.input.mcp.as_ref().map(|call| call.payload.clone()),
                    texts: cx
                        .input
                        .texts
                        .iter()
                        .map(|t| (t.path.as_str().to_owned(), t.text.clone()))
                        .collect(),
                });
            let hit = |marker: &str| cx.input.texts.iter().any(|t| t.text.contains(marker));
            if self.0.style == Style::AlwaysFlag {
                return Ok(Verdict::Flag(Detection {
                    categories: Vec::new(),
                    score: None,
                    entities: Vec::new(),
                }));
            }
            if hit("boom") {
                return Err(DriverFailure::Error);
            }
            if hit("bad") {
                return Ok(Verdict::Block(Blocked {
                    guardrail: self.0.name.to_owned(),
                    reason: "refused".to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }));
            }
            let masks: Vec<TextEdit> = cx
                .input
                .texts
                .iter()
                .filter(|t| t.text.contains("mask"))
                .map(|t| TextEdit {
                    path: t.path.clone(),
                    span: None,
                    replacement: "<MASKED>".to_owned(),
                })
                .collect();
            if !masks.is_empty() {
                return Ok(Verdict::Modify(GuardrailEdits {
                    texts: masks,
                    ..GuardrailEdits::default()
                }));
            }
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct Mounted {
    probe: Arc<McpProbe>,
    priority: i32,
    modes: Vec<&'static str>,
}

fn mounted(probe: &Arc<McpProbe>, priority: i32) -> Mounted {
    Mounted {
        probe: Arc::clone(probe),
        priority,
        modes: MCP_MODES.to_vec(),
    }
}

struct World {
    rig: Rig,
    hooks: GuardrailMcpHooks,
    principal: McpPrincipal,
    server: McpServerId,
}

async fn world(case: &str, members: &[Mounted]) -> World {
    let mut rig = Rig::open(case, Setup::default()).await;
    let mut registry = StaticGuardrailRegistry::new();
    for member in members {
        registry = registry
            .register(
                &[member.probe.name],
                Arc::new(Handle(Arc::clone(&member.probe))),
            )
            .unwrap();
        let id = GuardrailFixture::instance(
            rig.pg(),
            &InstanceSpec {
                priority: member.priority,
                modes: member.modes.iter().map(|m| (*m).to_owned()).collect(),
                ..InstanceSpec::new(member.probe.name, member.probe.name, Some(rig.stack.fx.org))
            },
        )
        .await
        .unwrap();
        GuardrailFixture::mount(rig.pg(), "org", rig.stack.fx.org.ulid(), id)
            .await
            .unwrap();
    }
    publish_all(&mut rig).await;
    let (binder, _) = wire_with(
        &rig,
        (registry, Arc::new(LoopbackEgressProvider::new())),
        (Arc::new(NoModelCalls), None),
    );
    let hooks = GuardrailMcpHooks::new(binder, rig.svc.snapshot.clone());
    let server = rig.stack.server;
    let principal = McpPrincipal {
        principal: rig.stack.principal().await,
        access: Effective {
            servers: [server].into_iter().collect(),
            ..Effective::default()
        },
        upstream_credential: None,
        consumed: HashSet::new(),
        headers: HeaderMap::new(),
        client_ip: None,
    };
    World {
        rig,
        hooks,
        principal,
        server,
    }
}

fn arguments(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        other => panic!("arguments are an object: {other}"),
    }
}

impl World {
    fn frozen(&self) -> Arc<dyn FrozenMcpHooks> {
        self.hooks.freeze(&self.principal, self.server)
    }

    async fn pre(&self, args: &Map<String, Value>) -> PreVerdict {
        self.frozen()
            .pre_call(&HookCall {
                server: self.server,
                tool: "echo",
                arguments: args,
            })
            .await
    }

    async fn during(&self, args: &Map<String, Value>) -> DuringVerdict {
        self.frozen()
            .during_call(&HookCall {
                server: self.server,
                tool: "echo",
                arguments: args,
            })
            .await
    }

    async fn post(&self, result: &Value) -> PostVerdict {
        let args = Map::new();
        self.frozen()
            .post_call(
                &HookCall {
                    server: self.server,
                    tool: "echo",
                    arguments: &args,
                },
                result,
            )
            .await
    }
}

fn reason_of(verdict: &PreVerdict) -> &str {
    match verdict {
        PreVerdict::Reject(refusal) => &refusal.reason,
        other => panic!("expected a rejection, got {other:?}"),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pre_mcp_call_blocks_rewrites_and_leaves_clean_arguments_alone() {
    bounded(async {
        let probe = McpProbe::new("mcp_probe", Style::Markers);
        let w = world("mcp_hooks_pre", &[mounted(&probe, 0)]).await;

        assert_eq!(
            w.pre(&arguments(json!({ "q": "hello", "n": 3 }))).await,
            PreVerdict::Proceed
        );
        assert_eq!(
            reason_of(&w.pre(&arguments(json!({ "q": "bad words" }))).await),
            "refused"
        );
        let rewritten = w
            .pre(&arguments(
                json!({ "q": "mask me", "n": 3, "nested": { "t": ["fine", "mask too"], "k/s": "mask" } }),
            ))
            .await;
        assert_eq!(
            rewritten,
            PreVerdict::Rewrite(arguments(json!({
                "q": "<MASKED>",
                "n": 3,
                "nested": { "t": ["fine", "<MASKED>"], "k/s": "<MASKED>" },
            })))
        );

        let seen = probe.seen();
        let first = &seen[0];
        assert_eq!(first.mode, Mode::PreMcpCall);
        assert_eq!(first.direction, Direction::Request);
        assert_eq!(first.server, w.server.to_string());
        assert_eq!(first.tool, "echo");
        assert_eq!(
            first.payload,
            Some(McpPayload::Arguments(json!({ "q": "hello", "n": 3 })))
        );
        assert_eq!(first.texts, vec![("/q".to_owned(), "hello".to_owned())]);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_flag_never_discards_the_edits_of_another_guardrail() {
    bounded(async {
        let flagger = McpProbe::new("mcp_flagger", Style::AlwaysFlag);
        let masker = McpProbe::new("mcp_masker", Style::Markers);
        let w = world(
            "mcp_hooks_flag_edit",
            &[mounted(&masker, 0), mounted(&flagger, 1)],
        )
        .await;

        let verdict = w.pre(&arguments(json!({ "q": "mask me" }))).await;
        assert_eq!(
            verdict,
            PreVerdict::Rewrite(arguments(json!({ "q": "<MASKED>" })))
        );
        assert!(
            !flagger.seen().is_empty() && !masker.seen().is_empty(),
            "both guardrails ran"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn post_mcp_call_redacts_text_blocks_and_refuses_what_it_cannot_scan() {
    bounded(async {
        let probe = McpProbe::new("mcp_probe_post", Style::Markers);
        let w = world("mcp_hooks_post", &[mounted(&probe, 0)]).await;

        let clean = json!({ "content": [{ "type": "text", "text": "all good" }], "isError": false });
        assert_eq!(w.post(&clean).await, PostVerdict::Pass);

        let redacted = w
            .post(&json!({
                "content": [{ "type": "text", "text": "mask this" }],
                "structuredContent": { "note": "mask that", "count": 2 },
                "isError": false,
            }))
            .await;
        assert_eq!(
            redacted,
            PostVerdict::Replace(json!({
                "content": [{ "type": "text", "text": "<MASKED>" }],
                "structuredContent": { "note": "<MASKED>", "count": 2 },
                "isError": false,
            }))
        );

        let blocked = w
            .post(&json!({ "content": [{ "type": "text", "text": "bad" }] }))
            .await;
        assert!(matches!(&blocked, PostVerdict::Reject(r) if r.reason == "refused"), "{blocked:?}");

        let image = w
            .post(&json!({ "content": [{ "type": "image", "data": "AAAA", "mimeType": "image/png" }] }))
            .await;
        assert!(
            matches!(image, PostVerdict::Reject(_)),
            "content that cannot be scanned is refused, not passed: {image:?}"
        );

        let seen = probe.seen();
        assert_eq!(seen[0].direction, Direction::Response);
        assert_eq!(seen[0].mode, Mode::PostMcpCall);
        assert_eq!(
            seen[0].texts,
            vec![("/content/0/text".to_owned(), "all good".to_owned())],
            "only the text of the result is scanned, not its type markers"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn during_mcp_call_aborts_on_a_block_and_passes_otherwise() {
    bounded(async {
        let probe = McpProbe::new("mcp_probe_during", Style::Markers);
        let w = world("mcp_hooks_during", &[mounted(&probe, 0)]).await;

        assert_eq!(
            w.during(&arguments(json!({ "q": "fine" }))).await,
            DuringVerdict::Pass
        );
        let aborted = w.during(&arguments(json!({ "q": "bad" }))).await;
        assert!(
            matches!(&aborted, DuringVerdict::Abort(r) if r.reason == "refused"),
            "{aborted:?}"
        );
        assert_eq!(
            w.during(&arguments(json!({ "q": "mask" }))).await,
            DuringVerdict::Pass,
            "a during guardrail cannot edit what is already on its way"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failing_guardrail_refuses_in_every_mode() {
    bounded(async {
        let probe = McpProbe::new("mcp_probe_boom", Style::Markers);
        let w = world("mcp_hooks_boom", &[mounted(&probe, 0)]).await;
        let args = arguments(json!({ "q": "boom" }));

        assert!(matches!(w.pre(&args).await, PreVerdict::Reject(_)));
        assert!(matches!(w.during(&args).await, DuringVerdict::Abort(_)));
        assert!(matches!(
            w.post(&json!({ "content": [{ "type": "text", "text": "boom" }] }))
                .await,
            PostVerdict::Reject(_)
        ));
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn instances_not_mounted_for_an_mcp_mode_do_not_check_it() {
    bounded(async {
        let probe = McpProbe::new("mcp_probe_pre_only", Style::Markers);
        let w = world(
            "mcp_hooks_modes",
            &[Mounted {
                probe: Arc::clone(&probe),
                priority: 0,
                modes: vec!["pre_mcp_call"],
            }],
        )
        .await;

        assert_eq!(
            reason_of(&w.pre(&arguments(json!({ "q": "bad" }))).await),
            "refused"
        );
        assert_eq!(
            w.during(&arguments(json!({ "q": "bad" }))).await,
            DuringVerdict::Pass
        );
        assert_eq!(
            w.post(&json!({ "content": [{ "type": "text", "text": "bad" }] }))
                .await,
            PostVerdict::Pass
        );
        assert_eq!(
            probe.seen().len(),
            1,
            "only the mounted mode ran the driver"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_metered_driver_cannot_check_an_mcp_call() {
    bounded(async {
        let probe = McpProbe::metered("mcp_probe_metered");
        let w = world("mcp_hooks_metered", &[mounted(&probe, 0)]).await;

        assert!(matches!(
            w.pre(&arguments(json!({ "q": "fine" }))).await,
            PreVerdict::Reject(_)
        ));
        assert!(probe.seen().is_empty(), "the driver was never called");
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_enforced_gateway_instance_without_consent_refuses_and_with_consent_checks() {
    bounded(async {
        let probe = McpProbe::new("mcp_probe_enforced", Style::Markers);
        let mut w = world("mcp_hooks_consent", &[]).await;
        let registry = StaticGuardrailRegistry::new()
            .register(&[probe.name], Arc::new(Handle(Arc::clone(&probe))))
            .unwrap();
        let id: GuardrailId = GuardrailFixture::instance(
            w.rig.pg(),
            &InstanceSpec {
                enforced: true,
                modes: MCP_MODES.iter().map(|m| (*m).to_owned()).collect(),
                ..InstanceSpec::new(probe.name, probe.name, None)
            },
        )
        .await
        .unwrap();
        publish_all(&mut w.rig).await;
        let (binder, _) = wire_with(
            &w.rig,
            (registry, Arc::new(LoopbackEgressProvider::new())),
            (Arc::new(NoModelCalls), None),
        );
        w.hooks = GuardrailMcpHooks::new(binder, w.rig.svc.snapshot.clone());

        assert!(
            matches!(
                w.pre(&arguments(json!({ "q": "fine" }))).await,
                PreVerdict::Reject(_)
            ),
            "an enforced instance the organization did not consent to fails closed"
        );
        assert!(probe.seen().is_empty());

        GuardrailFixture::consent(w.rig.pg(), w.rig.stack.fx.org, id, &["content"])
            .await
            .unwrap();
        publish_all(&mut w.rig).await;
        assert_eq!(
            reason_of(&w.pre(&arguments(json!({ "q": "bad" }))).await),
            "refused"
        );
        w.rig.close().await;
    })
    .await;
}

fn tool(name: &str, description: &str, schema_note: Option<&str>) -> ToolDef {
    ToolDef {
        name: name.to_owned(),
        description: Some(description.to_owned()),
        input_schema: json!({
            "type": "object",
            "properties": { "q": { "type": "string", "description": schema_note.unwrap_or("a query") } },
        }),
        read_only: false,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn description_scan_reports_a_version_only_with_a_scanning_instance_and_judges_each_tool() {
    bounded(async {
        let probe = McpProbe::new("mcp_probe_scan", Style::Markers);
        let mut rig = Rig::open("mcp_hooks_scan", Setup::default()).await;
        let registry = StaticGuardrailRegistry::new()
            .register(&[probe.name], Arc::new(Handle(Arc::clone(&probe))))
            .unwrap();
        let id = GuardrailFixture::instance(
            rig.pg(),
            &InstanceSpec {
                modes: vec!["pre_mcp_call".to_owned()],
                ..InstanceSpec::new(probe.name, probe.name, None)
            },
        )
        .await
        .unwrap();
        publish_all(&mut rig).await;
        let (binder, _) = wire_with(
            &rig,
            (registry, Arc::new(LoopbackEgressProvider::new())),
            (Arc::new(NoModelCalls), None),
        );
        let hooks = GuardrailMcpHooks::new(binder, rig.svc.snapshot.clone());
        assert_eq!(
            hooks.description_scan_version(),
            None,
            "an instance that does not ask to scan descriptions does not"
        );

        GuardrailFixture::set_params(rig.pg(), id, &json!({ "scan_descriptions": true }))
            .await
            .unwrap();
        publish_all(&mut rig).await;
        assert!(hooks.description_scan_version().is_some());

        let server = rig.stack.server;
        let batch = [
            tool("clean", "reads a file", None),
            tool("blocked", "this is bad", None),
            tool("masked", "please mask this", None),
            tool("schema_blocked", "fine", Some("bad schema text")),
            tool("schema_masked", "fine", Some("mask in the schema")),
        ];
        let verdicts = hooks.scan_descriptions(server, &batch).await.unwrap();
        assert_eq!(
            verdicts,
            BTreeMap::from([
                ("blocked".to_owned(), ScanVerdict::Block),
                (
                    "masked".to_owned(),
                    ScanVerdict::Redact("<MASKED>".to_owned())
                ),
                ("schema_blocked".to_owned(), ScanVerdict::Block),
                ("schema_masked".to_owned(), ScanVerdict::Block),
            ]),
            "an edit the description alone cannot carry is a block"
        );
        let scanned: Vec<String> = probe.seen().into_iter().map(|s| s.tool).collect();
        assert!(scanned.contains(&"clean".to_owned()));

        let unknown = McpServerId::new(Ulid::new());
        assert_eq!(
            hooks.scan_descriptions(unknown, &batch).await,
            Err(ScanUnavailable),
            "a server the snapshot does not hold cannot be scanned"
        );
        rig.close().await;
    })
    .await;
}
