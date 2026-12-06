//! Amazon Textract text detection (`DetectDocumentText` on `https://textract.{region}.amazonaws.com`),
//! served as the OCR endpoint of `aws_textract`. Only an inline document is accepted (a `data:`
//! URL of a JPEG, PNG, TIFF or PDF, sent as `Document.Bytes`): an S3 object a tenant names would be
//! read with the gateway's own role, and a fetched URL is not the gateway's to follow. The
//! synchronous operation reads one page, so a call is bounded and billed at one page and an answer
//! that claims more is refused. Requests are signed with SigV4 service `textract` under the
//! deployment's own AWS identity, and an organization's endpoint must be an official
//! `textract[-fips]` host in its region.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::Method;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, BoundUnit, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound,
    require_prices, unit_upper_bound,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_providers_core::adapter::BuildError;
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    Call, CostBoundProvider, DeploymentView, FamilyPorts, FrozenBody, FrozenRequest, OcrProvider,
    ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId, ProviderPorts, UnaryResult,
    UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, ocr};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bound::fail;
use crate::s3::require_sigv4;
use crate::transport::{Attempt, Host, Wire};
use crate::{
    BedrockAdapter, BedrockDeps, MAX_RESPONSE_BYTES, PROVEN_ZERO, check_params, malformed, refused,
};

pub const PROVIDER_ID: &str = "aws_textract";
pub const MODEL: &str = "detect-document-text";
const SERVICE: &str = "textract";
const TARGET: &str = "Textract.DetectDocumentText";
const CONTENT_TYPE: &str = "application/x-amz-json-1.1";
const ACCEPT: &str = "application/json";
const MAX_DOCUMENT_BYTES: usize = 10 * 1024 * 1024;
const PAGES_PER_CALL: u64 = 1;
const MIME_TYPES: [&str; 4] = ["image/jpeg", "image/png", "image/tiff", "application/pdf"];
const SUPPORTED: [&str; 2] = ["model", "document"];

/// The OCR adapter of Amazon Textract.
#[derive(Clone)]
pub struct TextractAdapter {
    aws: BedrockAdapter,
}

impl TextractAdapter {
    pub fn new(deps: BedrockDeps) -> Result<TextractAdapter, BuildError> {
        Ok(TextractAdapter {
            aws: BedrockAdapter::new(deps)?,
        })
    }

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

/// The base64 payload of the `data:` URL an OCR document names, checked to decode within the size
/// Textract accepts and to be one of the types it reads.
fn inline_bytes(document: &Value) -> Result<(String, usize), UpstreamError> {
    let kind = document
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(bad_request)?;
    let field = match kind {
        "document_url" | "image_url" => kind,
        _ => return Err(bad_request()),
    };
    let url = document
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(bad_request)?;
    let (head, payload) = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
        .ok_or_else(bad_request)?;
    let mime = head.strip_suffix(";base64").ok_or_else(bad_request)?;
    if !MIME_TYPES.contains(&mime) {
        return Err(bad_request());
    }
    let decoded = STANDARD.decode(payload).map_err(|_| bad_request())?;
    if decoded.is_empty() || decoded.len() > MAX_DOCUMENT_BYTES {
        return Err(bad_request());
    }
    Ok((payload.to_owned(), decoded.len()))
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

#[derive(Deserialize)]
struct Wired {
    #[serde(rename = "DocumentMetadata")]
    metadata: Metadata,
    #[serde(rename = "Blocks")]
    blocks: Vec<Block>,
}

#[derive(Deserialize)]
struct Metadata {
    #[serde(rename = "Pages")]
    pages: u64,
}

#[derive(Deserialize)]
struct Block {
    #[serde(rename = "BlockType")]
    kind: String,
    #[serde(rename = "Text")]
    text: Option<String>,
    #[serde(rename = "Page")]
    page: Option<u64>,
}

fn response(
    bytes: &[u8],
    model: &str,
    size: usize,
) -> Result<(ocr::Response, Usage), UpstreamError> {
    let wired: Wired = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let pages = wired.metadata.pages;
    if pages != PAGES_PER_CALL {
        return Err(malformed());
    }
    let lines = wired
        .blocks
        .into_iter()
        .filter(|block| block.kind == "LINE")
        .map(|block| match (block.page.unwrap_or(1), block.text) {
            (1, Some(text)) => Ok(text),
            _ => Err(malformed()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let output = ocr::Response {
        pages: vec![ocr::Page {
            index: 0,
            markdown: lines.join("\n"),
            extra: Extra::default(),
        }],
        model: Some(model.to_owned()),
        usage_info: Some(ocr::UsageInfo {
            pages_processed: pages,
            doc_size_bytes: Nullable::Value(u64::try_from(size).unwrap_or(u64::MAX)),
            extra: Extra::default(),
        }),
        extra: Extra::default(),
    };
    let mut usage = Usage {
        requests: 1,
        ..Usage::default()
    };
    usage
        .service
        .insert(ServiceUnit::OcrPages, Quantity::from_u64(pages));
    Ok((output, usage))
}

impl TextractAdapter {
    async fn ocr_call(
        &self,
        call: Call<'_, ocr::Request>,
    ) -> Result<(ocr::Response, Usage), UpstreamError> {
        let attempt = Attempt::of(&call).on(Host::Textract);
        let d: &DeploymentView<'_> = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let request = call.request;
        require_sigv4(attempt.credentials)?;
        if model != MODEL {
            return Err(bad_request());
        }
        check_params(&SUPPORTED, &present(&request), d)?;
        let (bytes, size) = inline_bytes(&request.document)?;
        let body = serde_json::to_vec(&json!({"Document": {"Bytes": bytes}}))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = d.base_url.as_str().to_owned();
        let wire = Wire {
            method: Method::POST,
            content_type: Some(CONTENT_TYPE),
            accept: ACCEPT,
            target: Some(TARGET),
            extra_headers: Vec::new(),
        };
        let out = self
            .aws
            .outbound_wire(&attempt, &url, SERVICE, "", Bytes::from(body), wire)
            .await?;
        let answer = self.aws.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        response(&answer, &model, size)
    }
}

impl Provider for TextractAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: ProtocolSet::EMPTY.with(Protocol::Ocr),
            params: ParamMatrix {
                supported: SUPPORTED.iter().map(|name| (*name).to_owned()).collect(),
            },
            usage_source: std::collections::BTreeMap::from([(
                Protocol::Ocr,
                litellm_domain::usage::UsageSource::Upstream,
            )]),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> std::collections::BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl OcrProvider for TextractAdapter {
    fn ocr<'a>(&'a self, call: Call<'a, ocr::Request>) -> UnaryResult<'a, ocr::Response> {
        Box::pin(self.ocr_call(call))
    }
}

impl CostBoundProvider for TextractAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .aws
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let FrozenBody::Media(MediaBody::Ocr(_)) = &req.body else {
            return Err(fail("ocr", "protocol_not_served"));
        };
        let ctx = PricingContext {
            at: self.aws.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        // Ruling 118: the page price before the pages are bounded.
        require_prices(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &BilledUnits::of(&Usage::estimated()).service(ServiceUnit::OcrPages),
            &ctx,
        )?;
        let inputs = BoundInputs {
            ocr_pages: Some(PAGES_PER_CALL),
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
