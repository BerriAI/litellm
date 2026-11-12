//! Per-request guardrail binding (§8.20.3, D8): resolves the frozen set for the request, builds
//! one plugin per mounted instance and hands the pipeline the bindings to append to its static
//! plugins. A `Route` verdict is not a plugin outcome: the pipeline asks [`BoundGuardrails::route`]
//! after `pre_call`, re-authorizes the target and recomputes the bound, and
//! [`BoundGuardrails::pin`] records a sticky session's target for the requests that follow.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::controls::RequestControls;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{FailurePolicy, OnFail};
use litellm_domain::guardrails::input::ScanScope;
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, MountSource, ResolveOptions, TeamGuardrailFlags,
};
use litellm_domain::ids::{GuardrailId, ModelGroupId, OrgId};
use litellm_domain::integrations::IntegrationScope;
use litellm_ports::config::{GuardrailConfigRow, ModelGroupRow};
use litellm_ports::guardrail::{ResolveCtx, ResolvedGuardrail, RoutePins};
use litellm_ports::provider::Protocol;
use serde_json::{Map, Value};
use url::Url;

use super::plugin::{GuardrailPlugin, GuardrailPluginSpec};
use super::resolver::{
    GuardrailBindError, GuardrailResolver, ResolveRequest, ResolveStage, ResolvedGuardrails,
};
use super::runner::{GuardrailInstance, GuardrailRunner};
use crate::auth::Principal;
use crate::plugins::{PluginBinding, PluginMode};

/// What the binder needs of one request. The guardrail fields of the body are in
/// `controls.guardrails`.
pub struct BindCtx<'a> {
    pub principal: &'a Principal,
    pub group: &'a ModelGroupRow,
    pub controls: &'a RequestControls,
    pub protocol: Protocol,
    pub stream: bool,
}

/// The target of a `Route` verdict. `sticky` asks for the session to be pinned to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteDecision {
    pub group: ModelGroupId,
    pub sticky: bool,
}

struct SessionPin {
    pins: Arc<dyn RoutePins>,
    org: OrgId,
    session: String,
    ttl: Duration,
}

struct Bound {
    plugin: Arc<GuardrailPlugin>,
    sticky: bool,
}

pub struct BoundGuardrails {
    pub bindings: Vec<PluginBinding>,
    pub set: FrozenGuardrailSet,
    plugins: Vec<Bound>,
    pinned: Option<ModelGroupId>,
    session: Option<SessionPin>,
}

impl BoundGuardrails {
    pub fn none() -> BoundGuardrails {
        BoundGuardrails {
            bindings: Vec::new(),
            set: FrozenGuardrailSet::default(),
            plugins: Vec::new(),
            pinned: None,
            session: None,
        }
    }

    /// The first `Route` verdict of the run, in set order; without one, the group the session
    /// is already pinned to. Read after every guardrail finished.
    pub fn route(&self) -> Option<RouteDecision> {
        self.plugins
            .iter()
            .find_map(|bound| {
                bound.plugin.route().map(|group| RouteDecision {
                    group,
                    sticky: bound.sticky,
                })
            })
            .or_else(|| {
                self.pinned.map(|group| RouteDecision {
                    group,
                    sticky: false,
                })
            })
    }

    /// Pins the session to an authorized route target when the verdict asked for it. A store
    /// that cannot be written costs the pin, never the request.
    pub async fn pin(&self, decision: &RouteDecision) {
        let Some(session) = self.session.as_ref().filter(|_| decision.sticky) else {
            return;
        };
        if let Err(error) = session
            .pins
            .set(session.org, &session.session, decision.group, session.ttl)
            .await
        {
            tracing::warn!(%error, org = %session.org, "a session route pin was not stored");
        }
    }
}

pub trait GuardrailBinder: Send + Sync {
    fn bind<'a>(
        &'a self,
        ctx: &'a BindCtx<'a>,
    ) -> BoxFuture<'a, Result<BoundGuardrails, GuardrailBindError>>;
}

/// The binder of a request that has no guardrails (static pipelines, tests of other features).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoGuardrails;

impl GuardrailBinder for NoGuardrails {
    fn bind<'a>(
        &'a self,
        _ctx: &'a BindCtx<'a>,
    ) -> BoxFuture<'a, Result<BoundGuardrails, GuardrailBindError>> {
        Box::pin(std::future::ready(Ok(BoundGuardrails::none())))
    }
}

pub struct SnapshotGuardrailBinder {
    resolver: Arc<GuardrailResolver>,
    runner: Arc<GuardrailRunner>,
    pins: Arc<dyn RoutePins>,
    pin_ttl: Duration,
}

impl SnapshotGuardrailBinder {
    pub fn new(
        resolver: Arc<GuardrailResolver>,
        runner: Arc<GuardrailRunner>,
        pins: Arc<dyn RoutePins>,
        pin_ttl: Duration,
    ) -> SnapshotGuardrailBinder {
        SnapshotGuardrailBinder {
            resolver,
            runner,
            pins,
            pin_ttl,
        }
    }

    async fn resolve(&self, ctx: &BindCtx<'_>) -> Result<ResolvedGuardrails, GuardrailBindError> {
        let facts = ResolveCtx {
            org: Some(ctx.principal.org),
            team: Some(ctx.principal.team),
            project: ctx.principal.project,
            key: ctx.principal.key,
            model_group: Some(ctx.group.id),
            tags: ctx.controls.tags.clone(),
        };
        self.resolver
            .resolve(&ResolveRequest {
                ctx: &facts,
                stage: ResolveStage::PreCall,
                team: TeamGuardrailFlags {
                    allow_request_modification: false,
                },
                opts: ResolveOptions::default(),
                fields: ctx.controls.guardrails.fields,
                requested: &ctx.controls.guardrails.requested,
            })
            .await
    }

    async fn pinned(&self, session: Option<&SessionPin>) -> Option<ModelGroupId> {
        let session = session?;
        match session.pins.get(session.org, &session.session).await {
            Ok(pinned) => pinned,
            Err(error) => {
                tracing::warn!(%error, org = %session.org, "a session route pin was not read");
                None
            }
        }
    }
}

const REQUEST_PATH_MODES: [Mode; 3] = [Mode::PreCall, Mode::DuringCall, Mode::PostCall];

fn params_of(row: &GuardrailConfigRow, overrides: Option<&Map<String, Value>>) -> Value {
    let mut params = match &row.params {
        Value::Object(params) => params.clone(),
        _ => Map::new(),
    };
    if let Some(overrides) = overrides {
        params.extend(
            overrides
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
    }
    Value::Object(params)
}

fn failure_of(row: &GuardrailConfigRow) -> Result<FailurePolicy, GuardrailBindError> {
    FailurePolicy::new(
        row.on_unreachable.unwrap_or(OnFail::Closed),
        row.on_error.unwrap_or(OnFail::Closed),
        row.timeout_ms
            .map_or(FailurePolicy::default().timeout(), |ms| {
                Duration::from_millis(u64::from(ms))
            }),
        row.num_retries.unwrap_or(0),
    )
    .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id })
}

fn endpoint_of(
    row: &GuardrailConfigRow,
    params: &Value,
) -> Result<Option<Url>, GuardrailBindError> {
    match params.get("api_base") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(base)) => Url::parse(base)
            .map(Some)
            .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id }),
        Some(_) => Err(GuardrailBindError::InvalidInstance { guardrail: row.id }),
    }
}

fn sticky_of(params: &Value) -> bool {
    params
        .get("sticky_session_routing")
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

fn instance_of(
    row: &GuardrailConfigRow,
    params: Value,
) -> Result<GuardrailInstance, GuardrailBindError> {
    let invalid = |_| GuardrailBindError::InvalidInstance { guardrail: row.id };
    let scan = ScanScope::from_params(&params).map_err(invalid)?;
    Ok(GuardrailInstance {
        scope: row
            .owner_org
            .map_or(IntegrationScope::Global, IntegrationScope::Org),
        endpoint: endpoint_of(row, &params)?,
        credential: row.credential_id,
        failure: failure_of(row)?,
        scan,
        cfg: ResolvedGuardrail {
            id: row.id,
            driver: row.driver.clone(),
            config: params,
            secrets: Default::default(),
        },
    })
}

impl SnapshotGuardrailBinder {
    fn plugin_for(
        &self,
        ctx: &BindCtx<'_>,
        resolved: &ResolvedGuardrails,
        id: GuardrailId,
    ) -> Result<Option<Bound>, GuardrailBindError> {
        let row = resolved
            .instances
            .get(&id)
            .ok_or(GuardrailBindError::InvalidInstance { guardrail: id })?;
        let modes: BTreeSet<Mode> = row.modes.iter().copied().collect();
        if !REQUEST_PATH_MODES.iter().any(|mode| modes.contains(mode)) {
            return Ok(None);
        }
        let member = resolved
            .set
            .members()
            .iter()
            .find(|member| member.guardrail == id)
            .cloned()
            .ok_or(GuardrailBindError::InvalidInstance { guardrail: id })?;
        let params = params_of(row, resolved.overrides.get(&id));
        let sticky = sticky_of(&params);
        let plugin = GuardrailPlugin::new(
            Arc::clone(&self.runner),
            GuardrailPluginSpec {
                name: row.name.clone(),
                member,
                instance: instance_of(row, params)?,
                modes,
                protocol: ctx.protocol,
                model: ctx.group.id,
                streaming: ctx.stream,
            },
        )?;
        Ok(Some(Bound {
            plugin: Arc::new(plugin),
            sticky,
        }))
    }
}

impl GuardrailBinder for SnapshotGuardrailBinder {
    fn bind<'a>(
        &'a self,
        ctx: &'a BindCtx<'a>,
    ) -> BoxFuture<'a, Result<BoundGuardrails, GuardrailBindError>> {
        Box::pin(async move {
            let resolved = self.resolve(ctx).await?;
            if resolved.set.members().is_empty() {
                return Ok(BoundGuardrails::none());
            }
            let plugins = resolved
                .set
                .members()
                .iter()
                .map(|member| self.plugin_for(ctx, &resolved, member.guardrail))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            tracing::info!(
                members = ?resolved
                    .set
                    .members()
                    .iter()
                    .map(|member| (member.guardrail.to_string(), source_names(&member.sources)))
                    .collect::<Vec<_>>(),
                "guardrails bound"
            );
            let session = ctx.controls.session_id.as_ref().map(|session| SessionPin {
                pins: Arc::clone(&self.pins),
                org: ctx.principal.org,
                session: session.clone(),
                ttl: self.pin_ttl,
            });
            let pinned = self.pinned(session.as_ref()).await;
            Ok(BoundGuardrails {
                bindings: plugins
                    .iter()
                    .map(|bound| bound.plugin.binding(PluginMode::Blocking))
                    .collect(),
                set: resolved.set,
                plugins,
                pinned,
                session,
            })
        })
    }
}

fn source_names(sources: &[MountSource]) -> Vec<String> {
    sources.iter().map(|source| format!("{source:?}")).collect()
}
