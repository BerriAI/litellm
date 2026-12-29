//! `set_response_headers`' remaining-usage headers of the model group that served a call:
//! `_remaining_usage` over the group's `tpm` and `rpm` and this minute's counts.

use std::{sync::Arc, time::SystemTime};

use axum::{
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use litellm_inference_decisions::types::catalog_row;
use litellm_model_catalog::Catalog;
use litellm_redis_store::{Number, router_usage::Kind};
use litellm_router_core::{Deployment, UsageWindow, health::current_minute};

use crate::{Gateway, headers::Routing, record, routing::Host, routing_cache::counter};

const TOKENS: [&str; 2] = ["x-ratelimit-remaining-tokens", "x-ratelimit-limit-tokens"];
const REQUESTS: [&str; 2] = [
    "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-requests",
];

/// A deployment's configured limit, which `_set_model_group_info` adds up over the group.
fn limit(deployment: &Deployment, kind: Kind) -> Option<Number> {
    let value = deployment.raw_params.get(<&str>::from(kind))?;
    value
        .as_i64()
        .map(Number::Int)
        .or_else(|| value.as_f64().map(Number::Float))
}

/// `_set_model_group_info`: the group's limit is its deployments' added up, where each but the
/// first falls back to the one the catalog holds for its model. With none, it is the first's own.
fn group_limit(deployments: &[Arc<Deployment>], catalog: &Catalog, kind: Kind) -> Option<Number> {
    let (first, rest) = deployments.split_first()?;
    let rest = rest.iter().filter_map(|deployment| {
        limit(deployment, kind).or_else(|| catalog_limit(deployment, catalog, kind))
    });
    limit(first, kind)
        .into_iter()
        .chain(rest)
        .reduce(|sum, limit| sum + limit)
        .or_else(|| catalog_limit(first, catalog, kind))
}

fn catalog_limit(deployment: &Deployment, catalog: &Catalog, kind: Kind) -> Option<Number> {
    let provider = Some(deployment.provider());
    let row = catalog_row(catalog, &deployment.params.model, provider)?;
    row.get(<&str>::from(kind))?.as_i64().map(Number::Int)
}

/// `_deployment_tracks_usage`, as far as the catalog decides it: whether it holds a limit for the
/// deployment's model.
pub(crate) fn has_catalog_limit<H: Host>(gateway: &Gateway<H>, deployment: &Deployment) -> bool {
    let cost_map = gateway.cost_map();
    [Kind::Tpm, Kind::Rpm]
        .into_iter()
        .any(|kind| catalog_limit(deployment, cost_map.catalog(), kind).is_some())
}

fn total(deployments: &[Arc<Deployment>], kind: Kind) -> Option<Number> {
    deployments
        .iter()
        .filter_map(|deployment| limit(deployment, kind))
        .reduce(|sum, limit| sum + limit)
}

/// What a model group's deployments are configured to serve a minute, added up over the group.
/// A limit no deployment sets is `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupLimits {
    pub tpm: Option<i64>,
    pub rpm: Option<i64>,
}

/// The limits of the model group `name` in `router`, by the name a request asks for it under.
/// `None` when `name` is no model group.
pub fn group_limits(router: &litellm_router_core::Router, name: &str) -> Option<GroupLimits> {
    let deployments = router.registry().group(name)?;
    Some(GroupLimits {
        tpm: whole(&deployments, Kind::Tpm),
        rpm: whole(&deployments, Kind::Rpm),
    })
}

/// The group's limit as the whole number the dynamic rate limiter divides among priorities. A
/// fractional total is no limit to it.
fn whole(deployments: &[Arc<Deployment>], kind: Kind) -> Option<i64> {
    match total(deployments, kind)? {
        Number::Int(limit) => Some(limit),
        Number::Float(_) => None,
    }
}

/// `_usage_total`: the counts that are `int`s, summed, `None` when there is none.
fn usage_total(counts: &[Option<Number>]) -> Option<i64> {
    counts
        .iter()
        .filter_map(|count| match count {
            Some(Number::Int(count)) => Some(*count),
            _ => None,
        })
        .reduce(|sum, count| sum.saturating_add(count))
}

fn remaining(limit: Number, used: Option<i64>) -> Number {
    let used = used.unwrap_or(0);
    match limit {
        Number::Int(limit) => Number::Int(limit.saturating_sub(used)),
        Number::Float(limit) => Number::Float(limit - used as f64),
    }
}

/// The headers `_remaining_usage` builds for `group`, tokens before requests.
async fn group_headers<H: Host>(gateway: &Gateway<H>, group: &str) -> Vec<(&'static str, Number)> {
    let Some(deployments) = gateway.router.registry().group(group) else {
        return Vec::new();
    };
    let cost_map = gateway.cost_map();
    let limit = |kind| group_limit(&deployments, cost_map.catalog(), kind);
    let limits = [
        (Kind::Tpm, TOKENS, limit(Kind::Tpm)),
        (Kind::Rpm, REQUESTS, limit(Kind::Rpm)),
    ];
    if limits.iter().all(|(_, _, limit)| limit.is_none()) {
        return Vec::new();
    }
    let minute = current_minute(SystemTime::now());
    let counters: Vec<_> = limits
        .iter()
        .flat_map(|(kind, _, _)| {
            deployments.iter().map(|deployment| {
                let window = UsageWindow {
                    deployment_id: deployment.id.clone(),
                    model: deployment.params.model.clone(),
                    minute: minute.clone(),
                };
                counter(&window, *kind)
            })
        })
        .collect();
    let counts = match gateway.routing().read_counters(&counters).await {
        Ok(counts) => counts,
        Err(error) => {
            tracing::warn!(%error, model_group = group, "model group usage was not read");
            return Vec::new();
        }
    };
    limits
        .into_iter()
        .zip(counts.chunks(deployments.len()))
        .filter_map(|((_, names, limit), counts)| Some((names, limit?, usage_total(counts))))
        .flat_map(|([remaining_name, limit_name], limit, used)| {
            [
                (remaining_name, remaining(limit, used)),
                (limit_name, limit),
            ]
        })
        .collect()
}

/// Writes the served group's remaining-usage headers to the call's record as defaults, which
/// `headers::render_response_headers` sends only where nothing else set a header of the same name,
/// as `apply_remaining_usage_headers` does.
pub(crate) async fn apply_remaining_usage_headers<H: Host>(
    State(gateway): State<Arc<Gateway<H>>>,
    request: Request,
    next: Next,
) -> Response {
    let response = next.run(request).await;
    let Some(group) = record::read(|entries| {
        entries
            .routing()
            .and_then(Routing::counted_group)
            .map(str::to_owned)
    })
    .flatten() else {
        return response;
    };
    for (name, value) in group_headers(&gateway, &group).await {
        if let Err(error) = record::default_header(name, value.to_json()) {
            tracing::error!(%error, header = name, "model group usage header was not written");
        }
    }
    response
}

#[cfg(test)]
mod tests {
    use litellm_router_core::DeploymentSpec;
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;

    fn deployment(params: Value) -> Arc<Deployment> {
        Arc::new(
            Deployment::from_spec(DeploymentSpec {
                model_name: "judge".to_owned(),
                litellm_params: params.as_object().unwrap().clone(),
                ..DeploymentSpec::default()
            })
            .unwrap(),
        )
    }

    fn gemini() -> Value {
        json!({"model": "gemini/gemini-decision-1"})
    }

    fn limited() -> Value {
        json!({"model": "gemini/gemini-decision-1", "rpm": 7})
    }

    #[rstest]
    #[case::one(&[gemini()], Some(1500))]
    #[case::two(&[gemini(), gemini()], Some(1500))]
    #[case::three(&[gemini(), gemini(), gemini()], Some(3000))]
    #[case::the_second_sets_its_own(&[gemini(), limited()], Some(7))]
    #[case::the_first_sets_its_own(&[limited(), gemini()], Some(1507))]
    #[case::a_model_with_no_row(&[json!({"model": "hosted_vllm/judge"})], None)]
    fn a_groups_limit_adds_up_as_python_adds_it(
        #[case] params: &[Value],
        #[case] expected: Option<i64>,
    ) {
        let rows = json!({"gemini/gemini-decision-1": {"litellm_provider": "gemini", "rpm": 1500}});
        let catalog = Catalog::parse(rows.to_string().as_bytes()).unwrap().value;
        let deployments: Vec<_> = params.iter().cloned().map(deployment).collect();

        assert_eq!(
            group_limit(&deployments, &catalog, Kind::Rpm),
            expected.map(Number::Int)
        );
    }
}
