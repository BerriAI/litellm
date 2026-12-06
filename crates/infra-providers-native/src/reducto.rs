//! Reducto document parsing, served as the OCR endpoint of `reducto`. Evidence is the vendor's
//! API reference (`docs.reducto.ai/api-reference/parse` and `.../upload`, read 2026-12-02, not
//! recorded): `POST {base}/upload?extension=` answers `file_id` and a `presigned_url`, the document
//! is `PUT` to that address, and `POST {base}/parse` takes `{input: "reducto://{file_id}",
//! settings: {model}}` and answers `usage.num_pages`, an optional `usage.credits` and a `result`
//! that is either `full` (`chunks[].content`) or `url` (`url`, `result_id`). The upload leg is
//! the vendor's documented presigned flow; the reference page does not describe how the file is
//! encoded, so it is verified only against a fake server (live acceptance register).
//!
//! The gateway never hands the vendor an address to fetch: the pipeline has already inlined the
//! document, which is uploaded. The presigned address and a `url` result are the vendor's to name
//! and are fetched without the gateway's credential, never downgraded from `https`, through the deployment's URL
//! policy. `settings.model` is pinned by the deployment's `settings_model` parameter, one of
//! `r-1`, `r-1-mini` or `legacy`; the vendor's own default moves on 2026-12-07 and is never relied
//! on, and a client field never sets it. The answer carries no per-page text in documented
//! fields, so the pages of the response are one page holding every chunk. The cost bound is
//! always unbounded: the number of pages a document holds is not known before the vendor reads
//! it, so a hard budget refuses the call at admission. Usage is the vendor's own: credits when it
//! reports them (the catalog prices `ocr_cost_per_credit`), otherwise the pages processed, which
//! settle `price_missing` rather than at a guess.

use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::Method;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{BilledUnits, PRICE_MISSING, Unboundable, require_prices};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, DeploymentView, FamilyPorts, FrozenBody, FrozenRequest,
    OcrProvider, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId, ProviderPorts,
    ResolvedCredentials, UnaryResult, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, ocr};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use crate::rest::{
    Attempt, MAX_RESPONSE_BYTES, Request, Rest, RestDeps, endpoint, header_credentials, json_of,
    malformed, refused,
};

pub const PROVIDER_ID: &str = "reducto";
/// Deployment parameter: the `settings.model` every parse is sent with.
pub const PARAM_SETTINGS_MODEL: &str = "settings_model";
const SETTINGS_MODELS: [&str; 3] = ["r-1", "r-1-mini", "legacy"];
const JSON: &str = "application/json";
const MAX_DOCUMENT_BYTES: usize = 50 * 1024 * 1024;
const SUPPORTED: [&str; 2] = ["model", "document"];
const EXTENSIONS: [(&str, &str); 5] = [
    ("application/pdf", "pdf"),
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/gif", "gif"),
    ("image/webp", "webp"),
];
const FILE_REFERENCE: &str = "reducto://";
const PAGE_SEPARATOR: &str = "\n\n";

pub fn adapter(deps: RestDeps) -> ReductoAdapter {
    ReductoAdapter {
        rest: Rest::new(deps),
    }
}

/// The OCR adapter of Reducto.
#[derive(Clone)]
pub struct ReductoAdapter {
    rest: Rest,
}

impl ReductoAdapter {
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                ocr: Some(Arc::clone(&adapter) as Arc<dyn OcrProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// The bytes and the file extension of the `data:` URL an OCR document names.
fn inline_document(document: &Value) -> Result<(Vec<u8>, &'static str), UpstreamError> {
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
    let extension = EXTENSIONS
        .iter()
        .find(|(known, _)| *known == media)
        .map(|(_, extension)| *extension)
        .ok_or_else(bad_request)?;
    let bytes = STANDARD.decode(payload).map_err(|_| bad_request())?;
    if bytes.is_empty() || bytes.len() > MAX_DOCUMENT_BYTES {
        return Err(bad_request());
    }
    Ok((bytes, extension))
}

fn present(request: &ocr::Request) -> Vec<String> {
    let named = [
        ("pages", request.pages.is_some()),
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

/// The `settings.model` the deployment pins; a deployment that names none, or one the vendor does
/// not list, is misconfigured and refused before anything is sent.
fn pinned_model(d: &DeploymentView<'_>) -> Result<&'static str, UpstreamError> {
    d.provider_params
        .get(PARAM_SETTINGS_MODEL)
        .and_then(|named| SETTINGS_MODELS.iter().find(|known| **known == named))
        .copied()
        .ok_or_else(|| {
            tracing::error!(deployment = %d.row.id, "reducto_settings_model_not_pinned");
            refused(UpstreamErrorClass::Server)
        })
}

#[derive(Deserialize)]
struct Upload {
    file_id: String,
    presigned_url: String,
}

#[derive(Deserialize)]
struct Parsed {
    usage: ParsedUsage,
    result: ParsedResult,
}

#[derive(Deserialize)]
struct ParsedUsage {
    num_pages: u64,
    #[serde(default)]
    credits: Option<serde_json::Number>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum ParsedResult {
    Full(Chunks),
    Url { url: String },
}

#[derive(Deserialize)]
struct Chunks {
    chunks: Vec<Chunk>,
}

#[derive(Deserialize)]
struct Chunk {
    content: String,
}

fn credits_of(number: &serde_json::Number) -> Result<Decimal, UpstreamError> {
    let text = number.to_string();
    Decimal::from_str(&text)
        .or_else(|_| Decimal::from_scientific(&text))
        .map_err(|_| malformed())
}

fn vendor_url(raw: &str) -> Result<Url, UpstreamError> {
    Url::parse(raw).map_err(|_| malformed())
}

fn usage_of(parsed: &ParsedUsage) -> Result<Usage, UpstreamError> {
    if parsed.num_pages == 0 {
        return Err(malformed());
    }
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    match &parsed.credits {
        Some(credits) => {
            let credits = Quantity::new(credits_of(credits)?).map_err(|_| malformed())?;
            usage.service.insert(ServiceUnit::OcrCredits, credits);
        }
        None => {
            tracing::warn!(
                event = "reducto_usage_without_credits",
                pages = parsed.num_pages
            );
            usage
                .service
                .insert(ServiceUnit::OcrPages, Quantity::from_u64(parsed.num_pages));
        }
    }
    Ok(usage)
}

fn response(chunks: &Chunks, pages: u64, model: &str, size: usize) -> ocr::Response {
    let markdown = chunks
        .chunks
        .iter()
        .map(|chunk| chunk.content.as_str())
        .collect::<Vec<_>>()
        .join(PAGE_SEPARATOR);
    ocr::Response {
        pages: vec![ocr::Page {
            index: 0,
            markdown,
            extra: Extra::default(),
        }],
        model: Some(model.to_owned()),
        usage_info: Some(ocr::UsageInfo {
            pages_processed: pages,
            doc_size_bytes: Nullable::Value(u64::try_from(size).unwrap_or(u64::MAX)),
            extra: Extra::default(),
        }),
        extra: Extra::default(),
    }
}

impl ReductoAdapter {
    async fn upload(
        &self,
        attempt: &Attempt<'_>,
        bytes: Vec<u8>,
        extension: &str,
    ) -> Result<String, UpstreamError> {
        let mut url = endpoint(attempt.deployment.base_url, "/upload");
        url.query_pairs_mut().append_pair("extension", extension);
        let answer = self
            .rest
            .exchange(
                attempt,
                Request {
                    method: Method::POST,
                    url,
                    content_type: Some(JSON),
                    headers: Vec::new(),
                    body: Bytes::from_static(b"{}"),
                },
                MAX_RESPONSE_BYTES,
            )
            .await?;
        let upload: Upload = serde_json::from_value(json_of(&answer)?).map_err(|_| malformed())?;
        self.rest
            .exchange_vendor(
                attempt,
                Request {
                    method: Method::PUT,
                    url: vendor_url(&upload.presigned_url)?,
                    content_type: None,
                    headers: Vec::new(),
                    body: Bytes::from(bytes),
                },
                MAX_RESPONSE_BYTES,
            )
            .await?;
        Ok(upload.file_id)
    }

    async fn parse(
        &self,
        attempt: &Attempt<'_>,
        file_id: &str,
        settings_model: &str,
    ) -> Result<Parsed, UpstreamError> {
        let body = serde_json::to_vec(&json!({
            "input": format!("{FILE_REFERENCE}{file_id}"),
            "settings": { "model": settings_model },
        }))
        .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let answer = self
            .rest
            .exchange(
                attempt,
                Request {
                    method: Method::POST,
                    url: endpoint(attempt.deployment.base_url, "/parse"),
                    content_type: Some(JSON),
                    headers: Vec::new(),
                    body: Bytes::from(body),
                },
                MAX_RESPONSE_BYTES,
            )
            .await?;
        serde_json::from_value(json_of(&answer)?).map_err(|_| malformed())
    }

    /// The chunks of a result: inline, or fetched from the address the vendor named.
    async fn chunks(
        &self,
        attempt: &Attempt<'_>,
        result: ParsedResult,
    ) -> Result<Chunks, UpstreamError> {
        match result {
            ParsedResult::Full(chunks) => Ok(chunks),
            ParsedResult::Url { url } => {
                let answer = self
                    .rest
                    .exchange_vendor(
                        attempt,
                        Request {
                            method: Method::GET,
                            url: vendor_url(&url)?,
                            content_type: None,
                            headers: Vec::new(),
                            body: Bytes::new(),
                        },
                        MAX_RESPONSE_BYTES,
                    )
                    .await?;
                serde_json::from_value(json_of(&answer)?).map_err(|_| malformed())
            }
        }
    }

    async fn ocr_call(
        &self,
        call: Call<'_, ocr::Request>,
    ) -> Result<(ocr::Response, Usage), UpstreamError> {
        let d: &DeploymentView<'_> = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let settings_model = pinned_model(d)?;
        let named = present(&call.request);
        if let Some(refused_param) = named
            .iter()
            .find(|name| !SUPPORTED.contains(&name.as_str()))
        {
            tracing::debug!(param = %refused_param, "reducto_param_not_expressible");
            return Err(bad_request());
        }
        let (bytes, extension) = inline_document(&call.request.document)?;
        let size = bytes.len();
        let attempt = Attempt::of(&call);
        let file_id = self.upload(&attempt, bytes, extension).await?;
        let parsed = self.parse(&attempt, &file_id, settings_model).await?;
        let usage = usage_of(&parsed.usage)?;
        let pages = parsed.usage.num_pages;
        let chunks = self.chunks(&attempt, parsed.result).await?;
        Ok((response(&chunks, pages, &model, size), usage))
    }
}

impl Provider for ReductoAdapter {
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(header_credentials(
            "authorization",
            format!("Bearer {}", key.expose()),
        ))
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY.with(Protocol::Ocr),
            params: ParamMatrix {
                supported: SUPPORTED.iter().map(|name| (*name).to_owned()).collect(),
            },
            usage_source: BTreeMap::from([(Protocol::Ocr, UsageSource::Upstream)]),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl OcrProvider for ReductoAdapter {
    fn ocr<'a>(&'a self, call: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response> {
        Box::pin(self.ocr_call(call))
    }
}

impl CostBoundProvider for ReductoAdapter {
    /// A model with no price is refused first; a priced one is still unbounded, as the pages of the
    /// document are the vendor's to count.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let deps = self.rest.deps();
        let entry = deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(unbounded("cost", PRICE_MISSING))?;
        // Ruling 118: the credit price, the unit a parse bills, before the protocol and the pages.
        let ctx = PricingContext {
            at: deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        require_prices(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &BilledUnits::of(&Usage::estimated()).service(ServiceUnit::OcrCredits),
            &ctx,
        )?;
        let FrozenBody::Media(MediaBody::Ocr(_)) = &req.body else {
            return Err(unbounded("ocr", "protocol_not_served"));
        };
        Err(unbounded("ocr_pages", "document_pages_unknown"))
    }
}

fn unbounded(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}
