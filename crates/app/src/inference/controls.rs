//! The request controls of a call (design §8.4.1): the context their rules are judged in, the
//! policies they narrow, the cache keys and bypass they imply, BYOK and simulated failures.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::time::Duration;

use litellm_domain::admission::priority::normalize_shares;
use litellm_domain::controls::rules::Capability;
use litellm_domain::controls::{
    ControlContext, FaultInjection, FaultKind, PriorityInputs, RequestControls,
};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::integrations::binding::origin_matches;
use litellm_domain::request_log::{ClientKind, classify_client};
use litellm_domain::router::policy::{ClientCredentialsMode, Hedge, UnsupportedPolicy};
use litellm_domain::router::retry::RetryPolicy;
use litellm_domain::router::timeouts::request_budget;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_ports::config::{DeploymentRow, GroupSettings, ModelGroupRow};
use litellm_ports::provider::UpstreamError;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::auth::Principal;
use crate::cache::{Bypass, CacheControls, KeyedControls};
use crate::config::Snapshot;
use crate::error::AppError;

/// The context the rules of the request's controls are judged in, for `group` as served to `p`.
pub fn control_context(
    snapshot: &Snapshot,
    p: &Principal,
    row: &ModelGroupRow,
    capabilities: BTreeSet<Capability>,
    allow_fault_injection: bool,
) -> Option<ControlContext> {
    let settings = row.settings.as_ref()?;
    let team = snapshot
        .orgs
        .get(&p.org)?
        .teams
        .iter()
        .find(|team| team.id == p.team)?;
    let shares = normalize_shares(
        &settings.admission.priority_reservation,
        settings.admission.default_priority,
    );
    Some(ControlContext {
        capabilities,
        group_flags: settings.routing.flags.clone(),
        group_max_retries: settings.routing.timeouts.max_retries,
        group_timeouts: settings.routing.timeouts.timeouts,
        group_cache_ttl: settings
            .cache
            .ttl()
            .map(|ttl| Duration::from_secs(u64::from(ttl.get()))),
        priority: PriorityInputs {
            team: team.priority_class.clone(),
            key: p.key_admission.priority_class.clone(),
            key_allowed: shares.keys().cloned().collect(),
            shares,
        },
        key_regions: None,
        key_cache_controls: p.key_admission.cache_controls.clone(),
        platform_allow_fault_injection: allow_fault_injection,
    })
}

/// The timeouts, retries and request budget of one call: the group's policy narrowed by the
/// request's `timeout`, `stream_timeout` and `num_retries` (all `Narrow`, so never wider than the
/// group's).
#[derive(Debug, Clone)]
pub struct CallPolicy {
    pub timeouts: Timeouts,
    pub retry: RetryPolicy,
    pub budget_ms: u64,
    /// The group's `mid_stream_continuation`.
    pub mid_stream_continuation: bool,
    /// The group's `fastest_response`, unless the request turned it off.
    pub hedge: Option<Hedge>,
}

pub fn call_policy(settings: &GroupSettings, c: &RequestControls) -> CallPolicy {
    let group = &settings.routing.timeouts;
    let max_retries = c
        .num_retries
        .map_or(group.max_retries, |n| n.min(group.max_retries));
    let mut timeouts = group.timeouts;
    if let Some(total) = c.timeout {
        timeouts.total_non_stream = total;
        timeouts.ttft = timeouts.ttft.min(total);
    }
    // `stream_timeout` narrows the first-token and the between-frames waits (A.3.13.1, `Narrow`
    // over `ttft` and `idle`; ruling 138): validated against both, it reaches the outbound call
    // through `CallPolicy.timeouts` like `timeout` does.
    if let Some(stream) = c.stream_timeout {
        timeouts.ttft = timeouts.ttft.min(stream);
        timeouts.idle = timeouts.idle.min(stream);
    }
    let mut retry = settings.routing.retry.clone();
    retry
        .per_class
        .values_mut()
        .for_each(|count| *count = (*count).min(max_retries));
    let ttft_ms = u64::try_from(timeouts.ttft.as_millis()).unwrap_or(u64::MAX);
    CallPolicy {
        timeouts,
        retry,
        budget_ms: request_budget(ttft_ms, max_retries),
        mid_stream_continuation: settings.routing.mid_stream_continuation,
        hedge: settings
            .routing
            .fastest_response
            .filter(|_| c.fastest_response != Some(false)),
    }
}

/// The unsupported-parameter policy of the call: the client's `drop_params` (a `GroupOpt`
/// control) overrides the deployment's.
pub fn unsupported_policy(c: &RequestControls, row: &DeploymentRow) -> UnsupportedPolicy {
    match c.drop_params {
        Some(true) => UnsupportedPolicy::Drop,
        Some(false) => UnsupportedPolicy::Reject,
        None => row.params.unsupported_params,
    }
}

/// A request from an agentic CLI (Claude Code, Codex; classified by `User-Agent`) that sets no
/// `drop_params` of its own drops the parameters a deployment cannot take, unless the group
/// turned `agentic_cli_drop_params` off (design A.3.13.3, `user-agent` row). The default is
/// applied after the controls are judged: it is not a client control and needs no flag.
pub fn with_agentic_cli_default(
    mut c: RequestControls,
    settings: &GroupSettings,
    headers: &[(String, String)],
) -> RequestControls {
    let agentic = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("user-agent"))
        .is_some_and(|(_, value)| {
            matches!(
                classify_client(value),
                ClientKind::ClaudeCode | ClientKind::Codex
            )
        });
    if agentic && c.drop_params.is_none() && settings.routing.agentic_cli_drop_params {
        c.drop_params = Some(true);
    }
    c
}

/// The result-affecting controls of the request, with the request's fallback lists resolved to
/// group ids (they select what answer a request gets, so each is part of the cache key).
pub fn keyed_controls(
    c: &RequestControls,
    fallbacks: BTreeMap<String, Vec<ModelGroupId>>,
) -> KeyedControls {
    let response = [
        ("merge_reasoning", c.response.merge_reasoning),
        (
            "signature_in_tool_call_id",
            c.response.signature_in_tool_call_id,
        ),
        ("validate_json_schema", c.response.validate_json_schema),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.map(|v| (name.to_owned(), Value::Bool(v))))
    .collect();
    let semantic_filter = [
        ("semantic_filter", c.headers.semantic_filter.clone()),
        (
            "semantic_filter_tools",
            (!c.headers.semantic_filter_tools.is_empty())
                .then(|| c.headers.semantic_filter_tools.join(",")),
        ),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.map(|v| (name.to_owned(), v)))
    .collect();
    KeyedControls {
        drop_params: c.drop_params,
        drop: c.drop.clone(),
        upstream_headers: c.upstream_headers.clone(),
        response,
        search_tool: c.search_tool.clone(),
        deployment_id: c.deployment_id,
        region: c.region.clone(),
        tags: c.tags.clone(),
        fallbacks,
        semantic_filter,
        min_quality_tier: c.headers.min_quality_tier.clone(),
        router_group: None,
    }
}

/// A request with its own credentials, a mock response or an injected fault never reads or
/// writes the cache (E-T19-1).
pub fn bypass(c: &RequestControls) -> Bypass {
    Bypass {
        credentials: c.credentials.is_some(),
        mock: c.mock.is_some(),
        fault_injection: c.fault_injection.is_some(),
    }
}

fn seconds(duration: Duration) -> Option<NonZeroU32> {
    NonZeroU32::new(u32::try_from(duration.as_secs()).unwrap_or(u32::MAX))
}

/// The cache controls of the request (A.3.13.2). A `max_age` of zero accepts no entry, which the
/// cache expresses as `no_cache`.
pub fn cache_controls(c: &RequestControls) -> CacheControls {
    CacheControls {
        no_cache: c.cache.no_cache == Some(true) || c.cache.max_age == Some(Duration::ZERO),
        no_store: c.cache.no_store == Some(true),
        ttl: c.cache.ttl.and_then(seconds),
        max_age: c.cache.max_age.and_then(seconds),
    }
}

/// The credentials a BYOK request brings to one deployment (§8.4.1.3).
pub struct Byok<'a> {
    pub key: &'a SecretValue,
    pub base: Option<Url>,
}

/// The request's own credentials if it has some and `deployment` opted in to them; an
/// `api_base` must also fall inside the deployment's allowed origins.
pub fn byok<'a>(
    c: &'a RequestControls,
    deployment: &DeploymentRow,
) -> Result<Option<Byok<'a>>, AppError> {
    let Some(credentials) = &c.credentials else {
        return Ok(None);
    };
    let refuse = |reason: &str| AppError::InvalidRequest {
        reason: reason.to_owned(),
    };
    let Some(opt_in) = &deployment.params.clientside_credentials else {
        return Err(refuse(
            "this deployment does not accept request credentials",
        ));
    };
    let base = match (&credentials.api_base, opt_in.mode) {
        (None, _) => None,
        (Some(_), ClientCredentialsMode::ApiKey) => {
            return Err(refuse("this deployment does not accept a request api_base"));
        }
        (Some(base), ClientCredentialsMode::ApiKeyAndBase) => {
            if !opt_in
                .allowed_origins
                .iter()
                .any(|entry| origin_matches(entry, base))
            {
                return Err(refuse("the request api_base is not an allowed origin"));
            }
            Some(base.clone())
        }
    };
    Ok(Some(Byok {
        key: &credentials.api_key,
        base,
    }))
}

/// The failure an injected fault produces on attempt `attempt_index`, without any upstream call:
/// the first `attempts` attempts fail (A.3.13.6).
pub fn injected_fault(c: &RequestControls, attempt_index: u16) -> Option<UpstreamError> {
    let FaultInjection { kind, attempts } = c.fault_injection?;
    if u32::from(attempt_index) >= attempts.get() {
        return None;
    }
    let (class, status) = match kind {
        FaultKind::RateLimit => (UpstreamErrorClass::RateLimited, 429),
        FaultKind::ContextWindow => (UpstreamErrorClass::ContextWindow, 400),
        FaultKind::ContentPolicy => (UpstreamErrorClass::ContentPolicy, 400),
        FaultKind::ServerError => (UpstreamErrorClass::Server, 500),
    };
    Some(UpstreamError {
        class,
        status: Some(status),
        provider_code: None,
        retry_after: None,
        sent: false,
    })
}

/// The failure of a mock that simulates an upstream timeout.
pub fn mock_timeout(c: &RequestControls) -> Option<UpstreamError> {
    c.mock
        .as_ref()
        .is_some_and(|mock| mock.timeout == Some(true))
        .then_some(UpstreamError {
            class: UpstreamErrorClass::Timeout,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false,
        })
}
