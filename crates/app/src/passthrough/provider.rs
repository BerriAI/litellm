//! The built-in provider passthrough (design §8.18.9, UD-28): `/{provider}/{path}` is served by a
//! deployment of the model group the request names. The base URL and the credential come from
//! the deployment alone, the caller's own never go upstream.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use litellm_domain::admission::models::Resolution;
use litellm_domain::cost::bound::{PRICE_REQUIRED, Unboundable};
use litellm_domain::ids::{OrgId, PassthroughEndpointId};
use litellm_domain::passthrough::provider::{
    AZURE_API_VERSION_QUERY, AZURE_DEFAULT_API_VERSION, PARAM_API_VERSION, PARAM_PROJECT_ID,
    PARAM_REGION, PARAM_SPACE_ID, WATSONX_DEFAULT_API_VERSION, WATSONX_VERSION_QUERY,
    azure_deployment, azure_path_with, bedrock_host_region, bedrock_path_with, chosen_api_version,
    exact_path, headers, methods, route_of, takes_deployment_credential, valid_azure_deployment,
    valid_region,
};
use litellm_domain::passthrough::route::{HttpMethod, PassthroughRoute, suffix_of};
use litellm_domain::passthrough::usage::{Exchange, Handler, parser};
use litellm_domain::router::policy::Endpoint;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::upstream_model_of;
use rust_decimal::Decimal;
use serde_json::Value;
use url::Url;

use super::{
    CloudRoute, FlatCost, PassthroughRequest, PassthroughResponse, PassthroughService,
    PassthroughTarget, UsageSpec, invalid,
};
use crate::admission::AdmissionFailure;
use crate::auth::{Principal, resolve_requested_model};
use crate::config::Snapshot;
use crate::error::AppError;
use crate::inference::check_wildcard;
use crate::router::{group_deployments, group_row};

/// The deployment that serves a request of `handler` for `org`: among the deployments of the
/// handler's provider that have a URL endpoint, the organization's own private one before a
/// platform one, then the heavier weight, then the lower id.
fn deployment_of(
    rows: &[DeploymentRow],
    org: OrgId,
    handler: Handler,
) -> Option<(&DeploymentRow, &Url)> {
    rows.iter()
        .filter(|row| row.provider == handler.catalog_provider())
        .filter_map(|row| match &row.endpoint {
            Endpoint::Url { base_url } => Some((row, base_url)),
            Endpoint::K8sService(_) => None,
        })
        .min_by_key(|(row, _)| (row.owner_org != Some(org), Reverse(row.weight), row.id))
}

/// The base of the deployment with the part of its path that the caller's path repeats removed:
/// the deployment `https://host/v1` serves `/openai/v1/models` at `https://host/v1/models`.
fn rebased(base: &Url, suffix: &str) -> Url {
    let mut url = base.clone();
    let held = base.path().trim_end_matches('/');
    let repeated = suffix
        .strip_prefix(held)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'));
    if !held.is_empty() && repeated {
        url.set_path("");
    }
    url
}

/// The base of a deployment for a provider that serves one fixed path (`exact`, `/v1/systemone`): the
/// deployment base without a trailing `/v1` (read as the server root) followed by that path, so the
/// request reaches `{base}/v1/systemone` however the base is written.
fn rooted(base: &Url, exact: &str) -> Url {
    let mut url = base.clone();
    let held = base.path().trim_end_matches('/');
    let root = held.strip_suffix("/v1").unwrap_or(held);
    url.set_path(&format!("{root}{exact}"));
    url
}

/// The base of a cloud provider route's deployment: a base that ends in `/v1` is read as the API
/// root when the caller's path starts with the version again (the legacy
/// `endpoint_under_api_base`), and always on OpenRouter, whose caller paths carry the version.
fn cloud_base(handler: Handler, base: &Url, suffix: &str) -> Url {
    let held = base.path().trim_end_matches('/');
    let repeats_version = suffix == "/v1" || suffix.starts_with("/v1/");
    match held.strip_suffix("/v1") {
        Some(root) if handler == Handler::Openrouter || repeats_version => {
            let mut url = base.clone();
            url.set_path(root);
            url
        }
        _ => rebased(base, suffix),
    }
}

/// The refusal of a request the catalog cannot price: refused at admission under every scope,
/// never billed as nothing (user ruling 45 of 2026-12-05).
fn price_required() -> AppError {
    AppError::Admission(AdmissionFailure::Unboundable(Unboundable {
        unit: "passthrough_request",
        reason: PRICE_REQUIRED,
    }))
}

/// A non-GET request the handler's parser does not meter is refused before its model is read or
/// anything is sent (coordinator ruling 114; ruling 118 price presence first): it could only be
/// settled at 0. A Cursor write is one (ruling 119).
fn metered_or_refused(handler: Handler, req: &PassthroughRequest) -> Result<(), AppError> {
    let metered = parser(handler).applies(&Exchange {
        method: req.method,
        path: &req.path,
        query: req.query.as_deref(),
        request_headers: &req.headers,
        request_body: &req.body,
        request_truncated: false,
        status: 0,
    });
    if req.method != HttpMethod::Get && !metered {
        tracing::warn!(
            event = "passthrough_provider_route_unmetered",
            handler = handler.name()
        );
        return Err(price_required());
    }
    Ok(())
}

/// The upstream model of `deployment` that a built-in provider route is priced under (user ruling
/// 45 of 2026-12-05 for the cloud routes, coordinator ruling 114 for every built-in route): a deployment whose
/// upstream model the catalog does not price is refused before anything is sent, so it is never
/// settled at 0.
fn priced_model(
    snapshot: &Snapshot,
    handler: Handler,
    captured: Option<&str>,
    deployment: &DeploymentRow,
) -> Result<String, AppError> {
    let model = upstream_model_of(deployment, captured).into_owned();
    if snapshot
        .entry_for(None, handler.catalog_provider(), &model, None)
        .is_none()
    {
        tracing::error!(
            event = "passthrough_provider_model_unpriced",
            deployment = %deployment.id,
            model = %model
        );
        return Err(price_required());
    }
    Ok(model)
}

/// What a cloud provider route (user ruling 45 of 2026-12-05) adds to the target, with `req`
/// rewritten for the deployment: the deployment's upstream `model` (from [`priced_model`])
/// replaces the one the caller named, and the deployment's own API version and watsonx scope are
/// the ones that go upstream.
fn cloud_route(
    handler: Handler,
    prefix: &str,
    model: &str,
    deployment: &DeploymentRow,
    base: &Url,
    req: &mut PassthroughRequest,
) -> Result<CloudRoute, AppError> {
    let region = match handler {
        Handler::Bedrock => Some(bedrock_region(deployment, base, model).ok_or(
            AppError::ModelUnavailable {
                group: deployment.model_group_id,
            },
        )?),
        _ => None,
    };
    rewrite(handler, prefix, deployment, model, req)?;
    Ok(CloudRoute {
        deployment: deployment.clone(),
        region,
    })
}

/// The signing region of a Bedrock deployment: its `region`, else its runtime host's, else the
/// model ARN's. An organization's deployment reaches only an official runtime host over https, in
/// the region it names (the Bedrock adapter's `endpoint_allowed`); `None` refuses the call.
fn bedrock_region(deployment: &DeploymentRow, base: &Url, model: &str) -> Option<String> {
    let configured = deployment
        .params
        .provider
        .get(PARAM_REGION)
        .map(String::as_str);
    let host_region = base.host_str().and_then(bedrock_host_region);
    let official = base.scheme() == "https"
        && base.port().is_none()
        && base.username().is_empty()
        && base.password().is_none()
        && host_region.is_some()
        && configured.is_none_or(|region| Some(region) == host_region);
    if deployment.owner_org.is_some() && !official {
        tracing::error!(event = "passthrough_bedrock_endpoint_refused", deployment = %deployment.id);
        return None;
    }
    let arn_region = || {
        let mut fields = model.split(':');
        (fields.next()? == "arn").then_some(())?;
        fields.next()?;
        (fields.next()? == "bedrock").then_some(())?;
        fields.next()
    };
    configured
        .or(host_region)
        .or_else(arn_region)
        .filter(|region| valid_region(region))
        .map(str::to_owned)
}

/// Puts the deployment's upstream `model` into the request in the place its provider reads it,
/// with the deployment's API version and (watsonx) scope.
fn rewrite(
    handler: Handler,
    prefix: &str,
    deployment: &DeploymentRow,
    model: &str,
    req: &mut PassthroughRequest,
) -> Result<(), AppError> {
    let unavailable = || AppError::ModelUnavailable {
        group: deployment.model_group_id,
    };
    match handler {
        Handler::Azure | Handler::AzureAi => {
            if azure_deployment(&req.path).is_some() {
                if !valid_azure_deployment(model) {
                    tracing::error!(event = "azure_deployment_name_invalid", deployment = %deployment.id);
                    return Err(unavailable());
                }
                req.path = azure_path_with(&req.path, model).ok_or_else(unavailable)?;
            }
            edit_body(req, false, |doc| {
                if let Some(named) = doc.get_mut("model") {
                    *named = Value::String(model.to_owned());
                }
            })?;
            let default = deployment
                .params
                .provider
                .get(PARAM_API_VERSION)
                .map_or(AZURE_DEFAULT_API_VERSION, String::as_str);
            req.query = Some(versioned(
                req.query.as_deref(),
                AZURE_API_VERSION_QUERY,
                default,
                Some(&deployment.params.client_api_versions),
            )?);
        }
        Handler::Bedrock => {
            req.path = bedrock_path_with(&req.path, model)
                .ok_or_else(|| invalid("the request does not name a model"))?;
        }
        Handler::NvidiaNim => {
            let below = req
                .path
                .strip_prefix(prefix)
                .and_then(|rest| rest.trim_start_matches('/').split_once('/'))
                .map(|(_, below)| below.to_owned())
                .ok_or_else(|| invalid("the request does not name a model"))?;
            req.path = format!("{prefix}/{below}");
        }
        Handler::Watsonx => {
            let params = &deployment.params.provider;
            let scope = params
                .get(PARAM_PROJECT_ID)
                .map(|id| (PARAM_PROJECT_ID, id))
                .or_else(|| params.get(PARAM_SPACE_ID).map(|id| (PARAM_SPACE_ID, id)));
            let Some((field, id)) = scope else {
                tracing::error!(event = "watsonx_deployment_without_scope", deployment = %deployment.id);
                return Err(unavailable());
            };
            edit_body(req, true, |doc| {
                doc.insert("model_id".to_owned(), Value::String(model.to_owned()));
                doc.remove(PARAM_PROJECT_ID);
                doc.remove(PARAM_SPACE_ID);
                doc.insert(field.to_owned(), Value::String(id.clone()));
            })?;
            let default = params
                .get(PARAM_API_VERSION)
                .map_or(WATSONX_DEFAULT_API_VERSION, String::as_str);
            req.query = Some(versioned(
                req.query.as_deref(),
                WATSONX_VERSION_QUERY,
                default,
                None,
            )?);
        }
        _ => edit_body(req, false, |doc| {
            if let Some(named) = doc.get_mut("model") {
                *named = Value::String(model.to_owned());
            }
        })?,
    }
    Ok(())
}

/// The request body with `edit` applied to its JSON object. A body that is not a JSON object is
/// left as it is, or refused when the edit is `required`.
fn edit_body(
    req: &mut PassthroughRequest,
    required: bool,
    edit: impl FnOnce(&mut serde_json::Map<String, Value>),
) -> Result<(), AppError> {
    let Ok(Value::Object(mut doc)) = serde_json::from_slice::<Value>(&req.body) else {
        return if required {
            Err(invalid("the request body is not a JSON object"))
        } else {
            Ok(())
        };
    };
    edit(&mut doc);
    let body = serde_json::to_vec(&Value::Object(doc))
        .map_err(|_| AppError::Internal("the request body cannot be written"))?;
    req.body = Bytes::from(body);
    Ok(())
}

/// The query with the API version parameter `key`: the caller's own when it names one (only one
/// of those `allowed` when the deployment restricts them), `default` otherwise. A version named
/// twice is refused, so the upstream cannot read a different one than the gateway judged.
fn versioned(
    query: Option<&str>,
    key: &str,
    default: &str,
    allowed: Option<&BTreeSet<String>>,
) -> Result<String, AppError> {
    let requested: Vec<String> = query
        .map(|q| {
            url::form_urlencoded::parse(q.as_bytes())
                .filter(|(name, _)| name == key)
                .map(|(_, value)| value.into_owned())
                .collect()
        })
        .unwrap_or_default();
    let query = query.filter(|q| !q.is_empty());
    match requested.as_slice() {
        [] => {
            let pair = url::form_urlencoded::Serializer::new(String::new())
                .append_pair(key, default)
                .finish();
            Ok(match query {
                Some(q) => format!("{q}&{pair}"),
                None => pair,
            })
        }
        [one]
            if allowed.is_none_or(|allowed| {
                chosen_api_version(default, Some(one.as_str()), allowed).is_some()
            }) =>
        {
            Ok(query.unwrap_or_default().to_owned())
        }
        [_] => Err(invalid("the API version is not allowed on this deployment")),
        _ => Err(invalid("the API version is named more than once")),
    }
}

impl PassthroughService {
    /// The largest request body a provider passthrough reads.
    pub fn provider_body_limit(&self) -> usize {
        self.p.cfg.default_body_limit
    }

    /// Serves a request of a built-in provider route for `principal`. The model group comes from
    /// the request; a request that names no model the handler can read is refused.
    pub async fn call_provider(
        &self,
        principal: &Principal,
        handler: Handler,
        mut req: PassthroughRequest,
    ) -> Result<PassthroughResponse, AppError> {
        let prefix = route_of(&req.path)
            .filter(|(found, _)| *found == handler)
            .map(|(_, prefix)| prefix)
            .filter(|_| methods(handler).contains(&req.method))
            .ok_or(AppError::NotFound)?;
        if req.body.len() > self.provider_body_limit() {
            return Err(AppError::PayloadTooLarge {
                limit_bytes: self.provider_body_limit(),
            });
        }
        let target = self.provider_target(principal, handler, prefix, &mut req)?;
        self.call(super::Caller::Keyed(principal), &target, req)
            .await
    }

    fn provider_target(
        &self,
        principal: &Principal,
        handler: Handler,
        prefix: &str,
        req: &mut PassthroughRequest,
    ) -> Result<PassthroughTarget, AppError> {
        // A path that leaves the provider prefix is not a route at all: it is refused before the
        // model is resolved or priced, so an escape attempt reads the same whatever it names.
        let route = match exact_path(handler) {
            Some(exact) => {
                PassthroughRoute::configured(&format!("{prefix}{exact}"), methods(handler), false)
            }
            None => PassthroughRoute::configured(prefix, methods(handler), true),
        }
        .map_err(|_| AppError::Internal("the provider route is not valid"))?;
        suffix_of(&route, &req.path).map_err(|_| AppError::NotFound)?;
        metered_or_refused(handler, req)?;
        let snapshot = self.p.snapshot.load();
        let model = parser(handler)
            .request_model(&Exchange {
                method: req.method,
                path: &req.path,
                query: req.query.as_deref(),
                request_headers: &req.headers,
                request_body: &req.body,
                request_truncated: false,
                status: 0,
            })
            .ok_or_else(|| invalid("the request does not name a model"))?;
        let resolved = match resolve_requested_model(&snapshot, principal, &model) {
            Resolution::Resolved(resolved) => resolved,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        let row = group_row(&snapshot, principal, resolved.group).ok_or(AppError::ModelNotFound)?;
        if row.settings.is_none() {
            return Err(AppError::ModelUnavailable { group: row.id });
        }
        check_wildcard(&snapshot, principal, row, &resolved)?;
        let deployments = group_deployments(&snapshot, principal, row.id);
        let (deployment, base) =
            deployment_of(&deployments, principal.org, handler).ok_or(AppError::ModelNotFound)?;
        let Some(credential) = deployment.credential_id else {
            tracing::error!(
                event = "passthrough_provider_deployment_without_credential",
                deployment = %deployment.id
            );
            return Err(AppError::ModelUnavailable { group: row.id });
        };
        let model = priced_model(&snapshot, handler, resolved.captured.as_deref(), deployment)?;
        let cloud = takes_deployment_credential(handler)
            .then(|| cloud_route(handler, prefix, &model, deployment, base, req))
            .transpose()?
            .map(Arc::new);
        let suffix = req.path.strip_prefix(prefix).unwrap_or_default();
        Ok(PassthroughTarget {
            id: PassthroughEndpointId::new(deployment.id.ulid()),
            org: deployment.owner_org,
            route,
            base: match (exact_path(handler), &cloud) {
                (Some(exact), _) => rooted(base, exact),
                (None, Some(_)) => cloud_base(handler, base, suffix),
                (None, None) => rebased(base, suffix),
            },
            credential: Some(credential),
            auth: super::EndpointAuth::Required,
            cost: FlatCost {
                per_request: Decimal::ZERO,
                max_per_request: None,
            },
            usage: UsageSpec::Provider(handler),
            body_limit: self.provider_body_limit(),
            allow_streaming: true,
            allowed_headers: BTreeSet::new(),
            provider_headers: headers(handler),
            deployment: Some(deployment.id),
            group: Some(row.id),
            response_id_fields: Vec::new(),
            cloud,
            priced_model: Some(model),
        })
    }
}
