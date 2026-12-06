//! Azure AI Document Intelligence (`analyze`) as the OCR endpoint of the `doc-intelligence/`
//! models of `azure_ai`. Evidence is the reference gateway's Rust crate
//! (`litellm-rust/crates/llms/src/azure_ai/ocr/document_intelligence/transformation.rs`, read
//! 2026-12-02, not recorded) and the vendor's analyze-document reference named by the ruling of
//! 2026-11-16: `POST {resource}/documentintelligence/documentModels/{model}:analyze?api-version=`
//! with `{"base64Source": ...}` answers `202` and an `Operation-Location` header, which is polled
//! with `GET` until `status` is `succeeded`; `analyzeResult.pages[].lines[].content` is the text.
//!
//! The call polls inside itself. The OCR endpoint is a unary call with no job of its own, so the
//! operation is awaited within the attempt's window (`total_non_stream` clamped to the request
//! budget), as the BFL image polling of the same plan is; a window that ends first is a `Timeout`.
//! `Operation-Location` is the vendor's to name: it is polled, with the deployment's credential,
//! only when it is `https`-or-`http` like the deployment, has no userinfo and its origin is the
//! deployment's own; anything else is refused before the credential leaves. The document is the
//! inline one the pipeline already holds (`base64Source`), never a URL the vendor is told to fetch.
//! Pages are billed as `ocr_cost_per_page` at the count the answer lists; a call that bills a
//! page count is bounded by the count the pipeline computed for the document (`OcrCall::pages`),
//! and a document whose pages are unknown is unbounded.

use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, BoundUnit, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound,
    require_prices, unit_upper_bound,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by};
use litellm_infra_providers_core::error::{classify, transport_error};
use litellm_infra_providers_core::retry_after::retry_after;
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    Call, DeploymentView, FrozenBody, FrozenRequest, ResolvedCredentials, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, ocr};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::refused;

/// The model prefix that selects Document Intelligence on an `azure_ai` deployment.
pub const MODEL_PREFIX: &str = "doc-intelligence/";
/// The `api-version` of the analyze call; a deployment names another with `api_version`.
pub const DEFAULT_API_VERSION: &str = "2024-11-30";
const VERSION_KEY: &str = "api_version";
const SUBSCRIPTION_KEY_HEADER: &str = "ocp-apim-subscription-key";
const OPERATION_LOCATION: &str = "operation-location";
const JSON: &str = "application/json";
const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const MAX_ERROR_BYTES: usize = 64 * 1024;
const MAX_DOCUMENT_BYTES: usize = 50 * 1024 * 1024;
const DEFAULT_POLL_PERIOD: Duration = Duration::from_secs(2);
const MAX_POLL_PERIOD: Duration = Duration::from_secs(30);
const MIN_POLL_PERIOD: Duration = Duration::from_secs(1);
const MEDIA_TYPES: [&str; 5] = [
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/bmp",
];

pub fn serves(model: &str) -> bool {
    model.starts_with(MODEL_PREFIX)
}

/// The Document Intelligence side of the azure_ai adapter.
#[derive(Clone)]
pub struct DocIntelligence {
    deps: CompatDeps,
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn malformed() -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(UpstreamErrorClass::Server)
    }
}

/// The model id of an `azure_ai` model name: the part after the prefix, as one path segment.
fn model_id(model: &str) -> Result<&str, UpstreamError> {
    let id = model.strip_prefix(MODEL_PREFIX).unwrap_or(model);
    let valid = !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !matches!(id, "." | "..");
    if valid { Ok(id) } else { Err(bad_request()) }
}

/// The bytes of the `data:` URL an OCR document names, as the `base64Source`.
fn base64_source(document: &Value) -> Result<String, UpstreamError> {
    let kind = match document.get("type").and_then(Value::as_str) {
        Some(kind @ ("document_url" | "image_url")) => kind,
        _ => return Err(bad_request()),
    };
    let field = document.get(kind).ok_or_else(bad_request)?;
    let url = field
        .as_str()
        .or_else(|| field.get("url").and_then(Value::as_str))
        .ok_or_else(bad_request)?;
    let (head, payload) = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .ok_or_else(bad_request)?;
    let media = head.strip_suffix(";base64").ok_or_else(bad_request)?;
    if !MEDIA_TYPES.contains(&media) {
        return Err(bad_request());
    }
    let bytes = STANDARD.decode(payload).map_err(|_| bad_request())?;
    if bytes.is_empty() || bytes.len() > MAX_DOCUMENT_BYTES {
        return Err(bad_request());
    }
    Ok(payload.to_owned())
}

/// The `pages` query of the analyze call: the request's 0-based numbers and `from-to` ranges as the
/// service's 1-based list. Any other shape is the tenant's bad request.
fn pages_query(pages: &Value) -> Result<String, UpstreamError> {
    let items = pages.as_array().filter(|items| !items.is_empty());
    let items = items.ok_or_else(bad_request)?;
    let token = |item: &Value| -> Option<String> {
        match item {
            Value::Number(number) => Some(number.as_u64()?.checked_add(1)?.to_string()),
            Value::String(range) => {
                let (from, to) = range.split_once('-')?;
                let (from, to): (u64, u64) = (from.trim().parse().ok()?, to.trim().parse().ok()?);
                (from <= to).then_some(())?;
                Some(format!("{}-{}", from.checked_add(1)?, to.checked_add(1)?))
            }
            _ => None,
        }
    };
    items
        .iter()
        .map(|item| token(item).ok_or_else(bad_request))
        .collect::<Result<Vec<_>, _>>()
        .map(|tokens| tokens.join(","))
}

fn present(request: &ocr::Request) -> Vec<String> {
    let named = [
        (
            "include_image_base64",
            request.include_image_base64.is_some(),
        ),
        ("image_limit", request.image_limit.is_some()),
        ("image_min_size", request.image_min_size.is_some()),
    ];
    named
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| (*name).to_owned())
        .chain(request.extra.keys().cloned())
        .collect()
}

/// The credential header of one request: an Azure AD token is a bearer, an `api-key` credential
/// is the service's subscription key. Anything else is refused.
fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    let (name, value): (HeaderName, String) = match credentials {
        ResolvedCredentials::AzureAd(token) => {
            (AUTHORIZATION, format!("Bearer {}", token.expose()))
        }
        ResolvedCredentials::Header { name, value } if name.as_str() == "api-key" => (
            HeaderName::from_static(SUBSCRIPTION_KEY_HEADER),
            value.expose().to_owned(),
        ),
        _ => return Err(refused(UpstreamErrorClass::Auth)),
    };
    let mut value = HeaderValue::from_str(&value).map_err(|_| refused(UpstreamErrorClass::Auth))?;
    value.set_sensitive(true);
    headers.insert(name, value);
    Ok(())
}

#[derive(Deserialize)]
struct Operation {
    status: Option<String>,
    #[serde(rename = "analyzeResult")]
    result: Option<AnalyzeResult>,
}

#[derive(Deserialize, Default)]
struct AnalyzeResult {
    #[serde(default)]
    pages: Vec<Page>,
}

#[derive(Deserialize)]
struct Page {
    #[serde(rename = "pageNumber")]
    number: Option<u64>,
    #[serde(default)]
    lines: Vec<Line>,
}

#[derive(Deserialize)]
struct Line {
    content: Option<String>,
}

/// What a poll answered: the result of a finished operation, or that it still runs.
enum Poll {
    Done(AnalyzeResult),
    Running,
}

fn poll_state(bytes: &[u8]) -> Result<Poll, UpstreamError> {
    let operation: Operation = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    match operation.status.as_deref() {
        Some("succeeded") => Ok(Poll::Done(operation.result.ok_or_else(malformed)?)),
        Some("running" | "notStarted") => Ok(Poll::Running),
        _ => Err(malformed()),
    }
}

fn response(
    result: AnalyzeResult,
    model: &str,
    size: usize,
) -> Result<(ocr::Response, Usage), UpstreamError> {
    if result.pages.is_empty() {
        return Err(malformed());
    }
    let pages = result
        .pages
        .into_iter()
        .map(|page| {
            let index = page
                .number
                .unwrap_or(1)
                .checked_sub(1)
                .and_then(|index| u32::try_from(index).ok())
                .ok_or_else(malformed)?;
            let markdown = page
                .lines
                .iter()
                .map(|line| line.content.as_deref().unwrap_or_default())
                .collect::<Vec<_>>()
                .join("\n");
            Ok(ocr::Page {
                index,
                markdown,
                extra: Extra::default(),
            })
        })
        .collect::<Result<Vec<_>, UpstreamError>>()?;
    let processed = u64::try_from(pages.len()).map_err(|_| malformed())?;
    let output = ocr::Response {
        pages,
        model: Some(model.to_owned()),
        usage_info: Some(ocr::UsageInfo {
            pages_processed: processed,
            doc_size_bytes: Nullable::Value(u64::try_from(size).unwrap_or(u64::MAX)),
            extra: Extra::default(),
        }),
        extra: Extra::default(),
    };
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    usage
        .service
        .insert(ServiceUnit::OcrPages, Quantity::from_u64(processed));
    Ok((output, usage))
}

/// The same origin: scheme, host and port, no userinfo.
fn same_origin(operation: &Url, base: &Url) -> bool {
    operation.origin().is_tuple()
        && operation.origin() == base.origin()
        && operation.username().is_empty()
        && operation.password().is_none()
}

struct Exchange {
    headers: HeaderMap,
    status: u16,
    body: Bytes,
}

impl DocIntelligence {
    pub fn new(deps: &CompatDeps) -> DocIntelligence {
        DocIntelligence { deps: deps.clone() }
    }

    fn analyze_url(
        &self,
        d: &DeploymentView<'_>,
        query: Option<&str>,
    ) -> Result<Url, UpstreamError> {
        let model = upstream_model_of(d.row, d.captured_model);
        let id = model_id(&model)?;
        let analyze = format!("{id}:analyze");
        let mut url = d.base_url.clone();
        url.set_query(None);
        url.path_segments_mut()
            .map_err(|()| refused(UpstreamErrorClass::Server))?
            .pop_if_empty()
            .extend(["documentintelligence", "documentModels", analyze.as_str()]);
        let version = d
            .provider_params
            .get(VERSION_KEY)
            .map_or(DEFAULT_API_VERSION, String::as_str);
        {
            let mut pairs = url.query_pairs_mut();
            pairs.append_pair("api-version", version);
            if let Some(pages) = query {
                pairs.append_pair("pages", pages);
            }
        }
        Ok(url)
    }

    async fn exchange(
        &self,
        transport: &Transport,
        call: &CallParts<'_>,
        method: Method,
        url: &Url,
        body: Bytes,
    ) -> Result<Exchange, UpstreamError> {
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static(JSON));
        if method == Method::POST {
            headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
        }
        authorize(&mut headers, call.credentials)?;
        let mut outgoing = http::Request::builder()
            .method(method)
            .uri(url.as_str())
            .body(body)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        *outgoing.headers_mut() = headers;
        let sent = transport.send(outgoing, &call.timeouts).await?;
        let status = sent.response.status.as_u16();
        let headers = sent.response.headers.clone();
        if !sent.response.status.is_success() {
            let body = sent
                .response
                .bytes_limited(MAX_ERROR_BYTES)
                .await
                .unwrap_or_default();
            return Err(UpstreamError {
                class: classify(status, &body, &[]),
                status: Some(status),
                provider_code: None,
                retry_after: retry_after(&headers, &["retry-after"], self.deps.clock.now()),
                sent: true,
            });
        }
        let body = sent
            .response
            .bytes_limited(MAX_RESPONSE_BYTES)
            .await
            .map_err(|err| UpstreamError {
                sent: true,
                ..transport_error(&err)
            })?;
        Ok(Exchange {
            headers,
            status,
            body,
        })
    }

    /// Submits the document and waits for the operation, polling at the pace the service asks.
    async fn analyze(
        &self,
        transport: &Transport,
        call: &CallParts<'_>,
        url: &Url,
        body: Bytes,
    ) -> Result<AnalyzeResult, UpstreamError> {
        let submitted = self
            .exchange(transport, call, Method::POST, url, body)
            .await?;
        if submitted.status != 202 {
            return Err(malformed());
        }
        let location = submitted
            .headers
            .get(OPERATION_LOCATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| Url::parse(value).ok())
            .ok_or_else(malformed)?;
        if !same_origin(&location, call.base_url) {
            tracing::error!(
                deployment = %call.deployment,
                "azure_ai_operation_location_outside_the_deployment_origin"
            );
            return Err(malformed());
        }
        loop {
            let polled = self
                .exchange(transport, call, Method::GET, &location, Bytes::new())
                .await?;
            match poll_state(&polled.body)? {
                Poll::Done(result) => return Ok(result),
                Poll::Running => {
                    let wait = retry_after(
                        &polled.headers,
                        &[RETRY_AFTER.as_str()],
                        self.deps.clock.now(),
                    )
                    .unwrap_or(DEFAULT_POLL_PERIOD)
                    .clamp(MIN_POLL_PERIOD, MAX_POLL_PERIOD);
                    tokio::time::sleep(wait).await;
                }
            }
        }
    }

    /// One OCR call: the credential is mapped to the service's header, the document is sent
    /// inline and the operation is awaited within the attempt's window.
    pub async fn ocr(
        &self,
        call: Call<'_, ocr::Request>,
    ) -> Result<(ocr::Response, Usage), UpstreamError> {
        let d: &DeploymentView<'_> = call.deployment;
        let request = &call.request;
        if !present(request).is_empty() {
            return Err(bad_request());
        }
        let query = request.pages.as_ref().map(pages_query).transpose()?;
        let source = base64_source(&request.document)?;
        let size = STANDARD
            .decode(&source)
            .map(|bytes| bytes.len())
            .map_err(|_| bad_request())?;
        let url = self.analyze_url(d, query.as_deref())?;
        let body = serde_json::to_vec(&json!({ "base64Source": source }))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let transport = Transport::new(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            d,
            PodRoute::of(&call),
        )?;
        let parts = CallParts {
            credentials: call.credentials,
            timeouts: call.timeouts,
            base_url: d.base_url,
            deployment: d.row.id,
        };
        let deadline = attempt_deadline(
            std::time::Instant::now(),
            call.timeouts.total_non_stream,
            call.request_budget,
        );
        let result = complete_by(
            self.analyze(&transport, &parts, &url, Bytes::from(body)),
            deadline,
        )
        .await?;
        let model = upstream_model_of(d.row, d.captured_model);
        response(result, &model, size).inspect_err(|_| {
            tracing::error!(deployment = %d.row.id, "azure_ai_document_intelligence_answer_unreadable");
        })
    }

    /// The upper bound of an OCR call: priced per page at the page count the pipeline computed
    /// for the document, unbounded when it could not tell.
    pub fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let fail = |unit, reason| Unboundable { unit, reason };
        let model = upstream_model_of(d.row, d.captured_model);
        let provider = litellm_ports::provider::ProviderId(crate::PROVIDER_ID.to_owned());
        let entry = self
            .deps
            .prices
            .model_for(price, d.row, &provider, &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let FrozenBody::Media(MediaBody::Ocr(ocr_call)) = &req.body else {
            return Err(fail("ocr", "protocol_not_served"));
        };
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        // Ruling 118: the page price before the page count, which a URL document leaves unknown.
        require_prices(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &BilledUnits::of(&Usage::estimated()).service(ServiceUnit::OcrPages),
            &ctx,
        )?;
        let inputs = BoundInputs {
            ocr_pages: ocr_call.pages,
            ..BoundInputs::default()
        };
        let mut usage = Usage {
            requests: 1,
            ..Usage::estimated()
        };
        usage.service.insert(
            ServiceUnit::OcrPages,
            unit_upper_bound(BoundUnit::OcrPages, &inputs)?,
        );
        price_upper_bound(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &ctx,
        )
    }
}

/// What one call's exchanges share.
struct CallParts<'a> {
    credentials: &'a ResolvedCredentials,
    timeouts: litellm_domain::router::Timeouts,
    base_url: &'a Url,
    deployment: litellm_domain::ids::DeploymentId,
}
