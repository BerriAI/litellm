//! The guardrails of the MCP gateway (design §8.10.8, §8.20.2): `pre_mcp_call`, `during_mcp_call`
//! and `post_mcp_call` run the instances mounted for the caller, and `pre_mcp_call` instances
//! that set `scan_descriptions` check tool descriptions when a catalog is refreshed. Every
//! failure refuses: an unresolvable set, a metered or restoring driver (an MCP call has no
//! operation to settle or restore into), an unusable instance, a refused check and edits that do
//! not fit the payload. A flag never discards the edits the other guardrails computed.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use futures_util::future::{BoxFuture, join_all};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, McpCall, McpPayload, RequestFacts, TextPath, TextRef, UnscannableRef,
};
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, InstanceStatus, MountCandidate, MountCandidates, MountSource,
    ResolveOptions, resolve,
};
use litellm_domain::guardrails::verdict::{AppliedEdits, Verdict};
use litellm_domain::ids::{GuardrailId, McpServerId, ModelGroupId};
use litellm_domain::mcp::filter::ScanVerdict;
use litellm_domain::mcp::pin::ToolDef;
use litellm_ports::config::GuardrailConfigRow;
use litellm_ports::guardrail::PiiVault;
use serde_json::{Map, Value};
use tokio::sync::OnceCell;

use super::binder::{
    CallerFacts, RefusingModels, SnapshotGuardrailBinder, facts_of, instance_of, params_of,
};
use super::resolver::Disclosure;
use super::runner::{GuardrailInstance, RequestModels, RunCtx, RunOutcome};
use crate::config::SnapshotHandle;
use crate::mcp::{
    DuringVerdict, FrozenMcpHooks, HookCall, HookGuardrails, HookRefusal, McpCallHooks, McpPrincipal, PostVerdict,
    PreVerdict, ScanUnavailable,
};

const MCP_MODES: [Mode; 3] = [Mode::PreMcpCall, Mode::DuringMcpCall, Mode::PostMcpCall];
const DESCRIPTION_PATH: &str = "/description";
const SCHEMA_PATH: &str = "/schema";
const UNAVAILABLE: &str = "the guardrail check was unavailable";
const UNUSABLE_EDIT: &str = "the guardrail edits did not fit the payload";

/// The MCP gateway's guardrail attachment, over the same resolver, runner and drivers as the
/// model request path.
#[derive(Clone)]
pub struct GuardrailMcpHooks {
    binder: Arc<SnapshotGuardrailBinder>,
    snapshot: SnapshotHandle,
}

impl GuardrailMcpHooks {
    pub fn new(
        binder: Arc<SnapshotGuardrailBinder>,
        snapshot: SnapshotHandle,
    ) -> GuardrailMcpHooks {
        GuardrailMcpHooks { binder, snapshot }
    }
}

struct Mounted {
    sets: BTreeMap<Mode, FrozenGuardrailSet>,
    instances: BTreeMap<GuardrailId, GuardrailInstance>,
}

impl Mounted {
    fn set(&self, mode: Mode) -> Option<&FrozenGuardrailSet> {
        self.sets.get(&mode).filter(|set| !set.members().is_empty())
    }
}

enum Checked {
    Clear(Option<AppliedEdits>),
    Refused(HookRefusal),
}

fn refusal(reason: &str) -> HookRefusal {
    HookRefusal {
        reason: reason.to_owned(),
    }
}

fn checked(outcome: RunOutcome) -> Checked {
    match outcome.verdict {
        Err(refused) => {
            tracing::error!(
                event = "mcp_guardrail_unavailable",
                guardrail = %refused.guardrail,
                "an MCP guardrail check did not complete"
            );
            Checked::Refused(refusal(UNAVAILABLE))
        }
        Ok(Verdict::Block(blocked)) => Checked::Refused(HookRefusal {
            reason: blocked.reason,
        }),
        Ok(Verdict::Route(_)) => Checked::Refused(refusal(UNAVAILABLE)),
        Ok(Verdict::Allow | Verdict::Flag(_) | Verdict::Modify(_)) => Checked::Clear(outcome.edits),
    }
}

fn mcp_facts(principal: &McpPrincipal, open: Disclosure) -> RequestFacts {
    let headers: Vec<(String, String)> = principal
        .headers
        .iter()
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect();
    facts_of(
        &principal.principal,
        (
            CallerFacts {
                headers: &headers,
                ..CallerFacts::default()
            },
            &[],
        ),
        open,
    )
}

fn escape(segment: &str) -> String {
    segment.replace('~', "~0").replace('/', "~1")
}

fn leaves(value: &Value, path: &str, texts: &mut Vec<TextRef>) {
    match value {
        Value::String(text) if !text.is_empty() => texts.push(TextRef {
            path: TextPath::new(path),
            text: text.clone(),
        }),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .for_each(|(i, item)| leaves(item, &format!("{path}/{i}"), texts)),
        Value::Object(map) => map
            .iter()
            .for_each(|(key, item)| leaves(item, &format!("{path}/{}", escape(key)), texts)),
        Value::String(_) | Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

struct Payload {
    texts: Vec<TextRef>,
    unscannable: Vec<UnscannableRef>,
}

fn argument_payload(arguments: &Value) -> Payload {
    let mut texts = Vec::new();
    leaves(arguments, "", &mut texts);
    Payload {
        texts,
        unscannable: Vec::new(),
    }
}

fn result_payload(result: &Value) -> Payload {
    let mut texts = Vec::new();
    let mut unscannable = Vec::new();
    for (index, item) in result
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let base = format!("/content/{index}");
        let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
        let text_at = |pointer: &str| item.pointer(pointer).and_then(Value::as_str);
        match (kind, text_at("/text"), text_at("/resource/text")) {
            ("text", Some(text), _) if !text.is_empty() => texts.push(TextRef {
                path: TextPath::new(format!("{base}/text")),
                text: text.to_owned(),
            }),
            ("text", Some(_), _) => {}
            ("resource", _, Some(text)) if !text.is_empty() => texts.push(TextRef {
                path: TextPath::new(format!("{base}/resource/text")),
                text: text.to_owned(),
            }),
            ("resource", _, Some(_)) => {}
            (kind, _, _) => unscannable.push(UnscannableRef {
                path: TextPath::new(&base),
                kind: if kind.is_empty() { "unknown" } else { kind }.to_owned(),
            }),
        }
    }
    if let Some(structured) = result.get("structuredContent") {
        leaves(structured, "/structuredContent", &mut texts);
    }
    Payload { texts, unscannable }
}

fn input_of(
    call: &HookCall<'_>,
    direction: Direction,
    payload: (Value, Payload),
) -> GuardrailInput {
    let (value, Payload { texts, unscannable }) = payload;
    GuardrailInput {
        direction,
        texts,
        images: Vec::new(),
        unscannable,
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: Some(McpCall {
            server: call.server.to_string(),
            tool: call.tool.to_owned(),
            payload: match direction {
                Direction::Request => McpPayload::Arguments(value),
                Direction::Response => McpPayload::Result(value),
            },
        }),
        model: ModelGroupId::new(call.server.ulid()),
        stream_holdback_chars: None,
    }
}

fn edited(payload: &mut Value, edits: &AppliedEdits) -> Result<(), ()> {
    if !edits.dropped.is_empty() {
        return Err(());
    }
    for edit in &edits.texts {
        match payload.pointer_mut(edit.path.as_str()) {
            Some(slot @ Value::String(_)) => *slot = Value::String(edit.text.clone()),
            _ => return Err(()),
        }
    }
    Ok(())
}

fn description_of(tool: &ToolDef) -> (Value, Payload) {
    let mut texts = Vec::new();
    if let Some(description) = tool.description.as_deref().filter(|text| !text.is_empty()) {
        texts.push(TextRef {
            path: TextPath::new(DESCRIPTION_PATH),
            text: description.to_owned(),
        });
    }
    schema_descriptions(&tool.input_schema, SCHEMA_PATH, &mut texts);
    let value = serde_json::json!({
        "description": tool.description,
        "input_schema": tool.input_schema,
    });
    (
        value,
        Payload {
            texts,
            unscannable: Vec::new(),
        },
    )
}

fn schema_descriptions(schema: &Value, path: &str, texts: &mut Vec<TextRef>) {
    match schema {
        Value::Array(items) => items
            .iter()
            .enumerate()
            .for_each(|(i, item)| schema_descriptions(item, &format!("{path}/{i}"), texts)),
        Value::Object(map) => {
            for (key, item) in map {
                let here = format!("{path}/{}", escape(key));
                match (key.as_str(), item) {
                    ("description", Value::String(text)) if !text.is_empty() => {
                        texts.push(TextRef {
                            path: TextPath::new(here),
                            text: text.clone(),
                        });
                    }
                    _ => schema_descriptions(item, &here, texts),
                }
            }
        }
        Value::String(_) | Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn scans_descriptions(row: &GuardrailConfigRow) -> bool {
    row.status == InstanceStatus::Active
        && row.modes.contains(&Mode::PreMcpCall)
        && params_of(row, None)
            .get("scan_descriptions")
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

impl GuardrailMcpHooks {
    fn instance_for(
        &self,
        row: &GuardrailConfigRow,
        (params, facts): (Value, RequestFacts),
    ) -> Option<GuardrailInstance> {
        let models = RequestModels(Arc::new(RefusingModels));
        let instance = match instance_of(
            row,
            params,
            (models, facts, PiiVault::default()),
            self.binder.default_timeout,
        ) {
            Ok(instance) => instance,
            Err(error) => {
                tracing::error!(event = "mcp_guardrail_instance_invalid", %error, guardrail = %row.id);
                return None;
            }
        };
        if self.binder.runner.metering(&instance).is_some()
            || self.binder.runner.restores(&instance)
        {
            tracing::error!(
                event = "mcp_guardrail_driver_unsupported",
                guardrail = %row.id,
                driver = %row.driver,
                "a metered or restoring guardrail cannot check an MCP call"
            );
            return None;
        }
        Some(instance)
    }

    async fn mount(&self, principal: &McpPrincipal) -> Option<Mounted> {
        let resolved = match self
            .binder
            .resolve_standalone(&principal.principal, None)
            .await
        {
            Ok(resolved) => resolved,
            Err(error) => {
                tracing::error!(event = "mcp_guardrails_unresolved", %error);
                return None;
            }
        };
        let sets: BTreeMap<Mode, FrozenGuardrailSet> = MCP_MODES
            .into_iter()
            .map(|mode| {
                let set = resolved.set.filtered(|member| {
                    !resolved.managed.contains(&member.guardrail)
                        && resolved
                            .instances
                            .get(&member.guardrail)
                            .is_some_and(|row| row.modes.contains(&mode))
                });
                (mode, set)
            })
            .collect();
        let wanted: BTreeSet<GuardrailId> = sets
            .values()
            .flat_map(|set| set.members().iter().map(|member| member.guardrail))
            .collect();
        let instances = wanted
            .into_iter()
            .map(|id| {
                let row = resolved.instances.get(&id)?;
                let open = resolved.disclosure.get(&id).copied().unwrap_or_default();
                let params = params_of(row, resolved.overrides.get(&id));
                let facts = mcp_facts(principal, open);
                Some((id, self.instance_for(row, (params, facts))?))
            })
            .collect::<Option<BTreeMap<_, _>>>()?;
        Some(Mounted { sets, instances })
    }

    fn scanners(&self, server: McpServerId) -> Option<Scanners> {
        let snapshot = self.snapshot.load();
        let owner = std::iter::once((None, &snapshot.global.mcp.servers))
            .chain(
                snapshot
                    .orgs
                    .iter()
                    .map(|(org, config)| (Some(*org), &config.mcp.servers)),
            )
            .find_map(|(org, servers)| servers.iter().any(|row| row.id == server).then_some(org))?;
        let configs = match owner {
            None => &snapshot.global.guardrails,
            Some(org) => &snapshot.orgs.get(&org)?.guardrails,
        };
        let rows: Vec<&GuardrailConfigRow> = configs
            .instances
            .iter()
            .filter(|row| row.owner_org == owner && scans_descriptions(row))
            .collect();
        let items = rows
            .iter()
            .map(|row| MountCandidate {
                guardrail: row.id,
                source: MountSource::Org,
                priority: row.priority,
                run_in_parallel: row.run_in_parallel,
                scan_raw_request: row.scan_raw_request,
            })
            .collect();
        let set = resolve(&MountCandidates { items }, &ResolveOptions::default());
        let instances = rows
            .into_iter()
            .map(|row| {
                Some((
                    row.id,
                    self.instance_for(row, (params_of(row, None), RequestFacts::default()))?,
                ))
            })
            .collect::<Option<BTreeMap<_, _>>>()?;
        Some(Scanners { set, instances })
    }

    async fn scan_one(
        &self,
        scanners: &Scanners,
        server: McpServerId,
        tool: &ToolDef,
    ) -> Option<ScanVerdict> {
        let (value, payload) = description_of(tool);
        let call = HookCall {
            server,
            tool: &tool.name,
            arguments: &Map::new(),
        };
        let input = input_of(&call, Direction::Request, (value, payload));
        let outcome = self
            .binder
            .runner
            .run(
                &scanners.set,
                Mode::PreMcpCall,
                &input,
                &RunCtx {
                    instances: &scanners.instances,
                    streaming: false,
                },
            )
            .await;
        match checked(outcome) {
            Checked::Refused(_) => Some(ScanVerdict::Block),
            Checked::Clear(None) => None,
            Checked::Clear(Some(edits)) => Some(redaction(tool, &edits)),
        }
    }
}

fn redaction(tool: &ToolDef, edits: &AppliedEdits) -> ScanVerdict {
    let only_description = edits.dropped.is_empty()
        && edits
            .texts
            .iter()
            .all(|edit| edit.path.as_str() == DESCRIPTION_PATH);
    match (only_description, edits.texts.first(), &tool.description) {
        (true, Some(edit), Some(_)) => ScanVerdict::Redact(edit.text.clone()),
        _ => ScanVerdict::Block,
    }
}

struct Scanners {
    set: FrozenGuardrailSet,
    instances: BTreeMap<GuardrailId, GuardrailInstance>,
}

impl McpCallHooks for GuardrailMcpHooks {
    fn freeze(&self, principal: &McpPrincipal, _server: McpServerId) -> Arc<dyn FrozenMcpHooks> {
        Arc::new(FrozenGuardrails {
            hooks: self.clone(),
            principal: principal.clone(),
            mounted: OnceCell::new(),
        })
    }

    fn description_scan_version(&self) -> Option<u64> {
        let snapshot = self.snapshot.load();
        let scans = |rows: &[GuardrailConfigRow]| rows.iter().any(scans_descriptions);
        (scans(&snapshot.global.guardrails.instances)
            || snapshot
                .orgs
                .values()
                .any(|config| scans(&config.guardrails.instances)))
        .then_some(snapshot.generation)
    }

    async fn scan_descriptions(
        &self,
        server: McpServerId,
        batch: &[ToolDef],
    ) -> Result<BTreeMap<String, ScanVerdict>, ScanUnavailable> {
        let Some(scanners) = self.scanners(server) else {
            tracing::error!(event = "mcp_description_scanners_unavailable", %server);
            return Err(ScanUnavailable);
        };
        if scanners.set.members().is_empty() {
            return Ok(BTreeMap::new());
        }
        let scanned = join_all(
            batch
                .iter()
                .map(|tool| self.scan_one(&scanners, server, tool)),
        )
        .await;
        Ok(batch
            .iter()
            .zip(scanned)
            .filter_map(|(tool, verdict)| Some((tool.name.clone(), verdict?)))
            .collect())
    }
}

struct FrozenGuardrails {
    hooks: GuardrailMcpHooks,
    principal: McpPrincipal,
    mounted: OnceCell<Option<Mounted>>,
}

impl FrozenGuardrails {
    async fn mounted(&self) -> Option<&Mounted> {
        self.mounted
            .get_or_init(|| self.hooks.mount(&self.principal))
            .await
            .as_ref()
    }

    async fn check(
        &self,
        mode: Mode,
        call: &HookCall<'_>,
        (direction, value, payload): (Direction, Value, Payload),
    ) -> Checked {
        let Some(mounted) = self.mounted().await else {
            return Checked::Refused(refusal(UNAVAILABLE));
        };
        let Some(set) = mounted.set(mode) else {
            return Checked::Clear(None);
        };
        let input = input_of(call, direction, (value, payload));
        let outcome = self
            .hooks
            .binder
            .runner
            .run(
                set,
                mode,
                &input,
                &RunCtx {
                    instances: &mounted.instances,
                    streaming: false,
                },
            )
            .await;
        checked(outcome)
    }
}

impl FrozenMcpHooks for FrozenGuardrails {
    fn pre_call<'a>(&'a self, call: &'a HookCall<'a>) -> BoxFuture<'a, PreVerdict> {
        Box::pin(async move {
            let arguments = Value::Object(call.arguments.clone());
            let payload = argument_payload(&arguments);
            match self
                .check(
                    Mode::PreMcpCall,
                    call,
                    (Direction::Request, arguments.clone(), payload),
                )
                .await
            {
                Checked::Refused(refused) => PreVerdict::Reject(refused),
                Checked::Clear(None) => PreVerdict::Proceed,
                Checked::Clear(Some(edits)) => {
                    let mut rewritten = arguments;
                    match (edited(&mut rewritten, &edits), rewritten) {
                        (Ok(()), Value::Object(map)) => PreVerdict::Rewrite(map),
                        _ => PreVerdict::Reject(refusal(UNUSABLE_EDIT)),
                    }
                }
            }
        })
    }

    fn during_call<'a>(&'a self, call: &'a HookCall<'a>) -> BoxFuture<'a, DuringVerdict> {
        Box::pin(async move {
            let arguments = Value::Object(call.arguments.clone());
            let payload = argument_payload(&arguments);
            match self
                .check(
                    Mode::DuringMcpCall,
                    call,
                    (Direction::Request, arguments, payload),
                )
                .await
            {
                Checked::Refused(refused) => DuringVerdict::Abort(refused),
                Checked::Clear(_) => DuringVerdict::Pass,
            }
        })
    }

    fn post_call<'a>(
        &'a self,
        call: &'a HookCall<'a>,
        result: &'a Value,
    ) -> BoxFuture<'a, PostVerdict> {
        Box::pin(async move {
            let payload = result_payload(result);
            match self
                .check(
                    Mode::PostMcpCall,
                    call,
                    (Direction::Response, result.clone(), payload),
                )
                .await
            {
                Checked::Refused(refused) => PostVerdict::Reject(refused),
                Checked::Clear(None) => PostVerdict::Pass,
                Checked::Clear(Some(edits)) => {
                    let mut replaced = result.clone();
                    match edited(&mut replaced, &edits) {
                        Ok(()) => PostVerdict::Replace(replaced),
                        Err(()) => PostVerdict::Reject(refusal(UNUSABLE_EDIT)),
                    }
                }
            }
        })
    }

    fn guardrails(&self) -> HookGuardrails {
        match self.mounted.get() {
            Some(Some(mounted)) if MCP_MODES.iter().all(|mode| mounted.set(*mode).is_none()) => {
                HookGuardrails::None
            }
            Some(Some(_)) => HookGuardrails::Bound,
            _ => HookGuardrails::Unknown,
        }
    }
}
