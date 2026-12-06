//! `POST /v1/ocr` (design §8.18.3 A table, §8.18.2 body limits): the endpoint over the native
//! `OcrProvider`, and the step before it that makes the document the request names inline.
//!
//! The upstream carries the gateway's credentials, so it never receives an address or a file id
//! the client wrote. A document given by URL is fetched by the gateway through the outbound URL
//! policy and sent inline; a stored file is refused. The billed pages are the ones the request
//! lists, else the pages the document header (a PDF page tree) declares, else the deployment's
//! `max_pages_per_request`.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::money::Quantity;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope, MediaBody, OcrCall};
use litellm_ports::provider::{Call, CallResult, FrozenBody, Outcome, Protocol, ProviderPorts};
use litellm_protocol::ocr::{Request, Response};
use serde_json::{Map, Value, json};
use url::Url;

use super::embeddings::Never;
use super::media::{
    never_streams, no_output_cap, prepare_media, unmetered, unreadable, user_identities,
};
use super::media_gate::pointer_free_inline;
use super::{CallEndpoint, InferenceConfig, PipelineServices, Prepared, unique_keys};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;

/// The largest document, fetched or inline (design §8.18.2).
pub const MAX_DOCUMENT_BYTES: u64 = 50 * 1024 * 1024;

/// The document types the gateway takes and what their first bytes must look like.
const PDF: &str = "application/pdf";
pub(crate) const IMAGES: [&str; 4] = ["image/png", "image/jpeg", "image/webp", "image/gif"];

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// The media type and bytes of a `data:<type>;base64,<payload>` URL.
fn data_url(url: &str) -> Option<(String, Bytes)> {
    let rest = url.trim_start().strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    let media = meta.strip_suffix(";base64")?.to_ascii_lowercase();
    let bytes = STANDARD.decode(payload.trim()).ok()?;
    Some((media, Bytes::from(bytes)))
}

pub(crate) fn looks_like(media: &str, bytes: &[u8]) -> bool {
    match media {
        PDF => bytes.starts_with(b"%PDF-"),
        "image/png" => bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg" => bytes.starts_with(b"\xff\xd8\xff"),
        "image/gif" => bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a"),
        "image/webp" => {
            bytes.starts_with(b"RIFF") && bytes.get(8..12).is_some_and(|tag| tag == b"WEBP")
        }
        _ => false,
    }
}

fn accepted(media: &str) -> bool {
    media == PDF || IMAGES.contains(&media)
}

/// The URL a `document` object carries and the field it stands in.
fn document_url(document: &Value) -> Result<(&'static str, &str), String> {
    let object = document
        .as_object()
        .ok_or_else(|| "`document` must be an object".to_owned())?;
    let field = match object.get("type").and_then(Value::as_str) {
        Some("document_url") => "document_url",
        Some("image_url") => "image_url",
        Some("file") => {
            return Err("a stored file cannot be named here: send the document itself".to_owned());
        }
        _ => return Err("`document` is neither a document nor an image".to_owned()),
    };
    let value = object
        .get(field)
        .ok_or_else(|| format!("`document` has no `{field}`"))?;
    let url = value
        .as_str()
        .or_else(|| value.get("url").and_then(Value::as_str))
        .ok_or_else(|| format!("`{field}` is not a URL"))?;
    Ok((field, url))
}

/// The pages `pages` lists: whole numbers (0-based) and `from-to` ranges; `None` when it is not
/// such a list, so that the document decides.
pub fn listed_pages(pages: &Value) -> Option<u64> {
    let items = pages.as_array()?;
    items.iter().try_fold(0u64, |total, item| {
        let count = match item {
            Value::Number(number) => {
                number.as_u64()?;
                1
            }
            Value::String(range) => {
                let (from, to) = range.split_once('-')?;
                let (from, to): (u64, u64) = (from.trim().parse().ok()?, to.trim().parse().ok()?);
                to.checked_sub(from)?.checked_add(1)?
            }
            _ => return None,
        };
        total.checked_add(count)
    })
}

const OBJECT_END: &[u8] = b"endobj";

fn skip_space(data: &[u8], at: usize) -> usize {
    let spaces = data
        .get(at..)
        .unwrap_or_default()
        .iter()
        .take_while(|byte| byte.is_ascii_whitespace())
        .count();
    at.saturating_add(spaces)
}

fn find(data: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    data.get(from..)?
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|at| at.saturating_add(from))
}

/// Whether the object `obj` has `/Type /name` exactly (`/Page` is not `/Pages`).
fn has_type(obj: &[u8], name: &[u8]) -> bool {
    let mut from = 0usize;
    while let Some(at) = find(obj, b"/Type", from) {
        let value = skip_space(obj, at.saturating_add(5));
        let end = value.saturating_add(1).saturating_add(name.len());
        let slash_name = obj.get(value..end).unwrap_or_default();
        let delimited = obj
            .get(end)
            .is_none_or(|byte| byte.is_ascii_whitespace() || b"/<>[]()%".contains(byte));
        if slash_name.first() == Some(&b'/') && slash_name.get(1..) == Some(name) && delimited {
            return true;
        }
        from = at.saturating_add(5);
    }
    false
}

fn count_in(obj: &[u8]) -> Option<u64> {
    let at = find(obj, b"/Count", 0)?;
    let digits: Vec<u8> = obj
        .get(skip_space(obj, at.saturating_add(6))..)?
        .iter()
        .copied()
        .take_while(u8::is_ascii_digit)
        .collect();
    std::str::from_utf8(&digits).ok()?.parse().ok()
}

/// The pages a PDF declares in its page tree, as an upper bound: the largest `/Count` of a
/// `/Pages` node and the number of `/Page` leaves, whichever is more. `None` when the page tree
/// cannot be read whole (object streams, encryption) or there is none.
pub fn pdf_pages(data: &[u8]) -> Option<u64> {
    if find(data, b"/ObjStm", 0).is_some() || find(data, b"/Encrypt", 0).is_some() {
        return None;
    }
    let mut leaves = 0u64;
    let mut counted: Option<u64> = None;
    let mut from = 0usize;
    while let Some(end) = find(data, OBJECT_END, from) {
        let obj = data.get(from..end)?;
        if has_type(obj, b"Pages") {
            counted = counted.max(count_in(obj));
        } else if has_type(obj, b"Page") {
            leaves = leaves.saturating_add(1);
        }
        from = end.saturating_add(OBJECT_END.len());
    }
    let pages = counted.unwrap_or(0).max(leaves);
    (pages > 0).then_some(pages)
}

/// The pages the request will be billed at most, from what the request itself says.
pub fn billed_pages(request: &Request) -> Option<u64> {
    if let Some(listed) = request.pages.as_ref().and_then(listed_pages) {
        return Some(listed);
    }
    let (_, url) = document_url(&request.document).ok()?;
    let (media, bytes) = data_url(url)?;
    if media == PDF {
        pdf_pages(&bytes)
    } else {
        Some(1)
    }
}

fn settled_usage(usage: Usage, response: &Response, pages: Option<u64>) -> Usage {
    if !unmetered(&usage) {
        return usage;
    }
    let reported = response
        .usage_info
        .as_ref()
        .map(|info| info.pages_processed);
    let (processed, source) = match (reported, pages) {
        (Some(processed), _) => (processed, UsageSource::Upstream),
        (None, Some(pages)) => (pages, UsageSource::Estimated),
        (None, None) => (
            u64::try_from(response.pages.len()).unwrap_or(u64::MAX),
            UsageSource::Estimated,
        ),
    };
    let mut settled = Usage {
        usage_source: source,
        ..usage
    };
    settled
        .service
        .insert(ServiceUnit::OcrPages, Quantity::from_u64(processed));
    settled
}

pub struct OcrEndpoint;

impl CallEndpoint for OcrEndpoint {
    type Req = Request;
    type Resp = Response;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::Ocr;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;
    const STRICT_BODY: bool = true;

    no_output_cap!(Request);
    never_streams!(Request);

    fn unknown_keys(req: &Request) -> Vec<String> {
        super::extra_gate::top_level(&req.extra)
    }

    fn top_extra(req: &mut Request) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &Request) -> &str {
        &req.model
    }

    fn n(_: &Request) -> u32 {
        1
    }

    fn frozen_body(req: &Request) -> FrozenBody {
        FrozenBody::Media(MediaBody::Ocr(OcrCall {
            request: req.clone(),
            pages: billed_pages(req),
        }))
    }

    fn identities(_: &Request) -> RequestIdentities {
        user_identities(None)
    }

    fn prefix_messages(_: &Request) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(_: &Request) -> String {
        String::new()
    }

    fn check(req: &Request, _: &InferenceConfig) -> Result<(), String> {
        let (_, url) = document_url(&req.document)?;
        let (media, bytes) =
            data_url(url).ok_or_else(|| "the document must be sent inline".to_owned())?;
        if !accepted(&media) || !looks_like(&media, &bytes) {
            return Err("the document is not a PDF or an image of a supported type".to_owned());
        }
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_DOCUMENT_BYTES {
            return Err("the document is larger than the limit".to_owned());
        }
        let Value::Object(mut fields) = serde_json::to_value(req).map_err(|_| unreadable())? else {
            return Err(unreadable());
        };
        fields.remove("document");
        pointer_free_inline(&Value::Object(fields))
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: Request,
    ) -> BoxFuture<'a, Result<Prepared<Request>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Ocr)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Request>,
    ) -> Option<CallResult<'a, Response, Never>> {
        let pages = billed_pages(&call.request);
        ports.families.ocr.as_ref().map(|port| {
            let pending = port.ocr(call);
            let result: CallResult<'a, Response, Never> = Box::pin(async move {
                let (response, usage) = pending.await?;
                let usage = settled_usage(usage, &response, pages);
                Ok(Outcome::Complete(response, usage))
            });
            result
        })
    }

    fn mock_response(
        _: &Request,
        model: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Response, serde_json::Error> {
        serde_json::from_value(json!({
            "pages": [],
            "model": model,
            "usage_info": { "pages_processed": 0 },
        }))
    }
}

/// Makes the document of an OCR request inline before the request enters the pipeline.
pub struct OcrDocuments {
    fetcher: Arc<dyn DocumentFetcher>,
    max_bytes: u64,
}

impl OcrDocuments {
    pub fn new(fetcher: Arc<dyn DocumentFetcher>) -> OcrDocuments {
        OcrDocuments {
            fetcher,
            max_bytes: MAX_DOCUMENT_BYTES,
        }
    }

    /// The request body with a document given by URL replaced by the document itself, inline.
    /// A body that repeats a key, or names a stored file, is refused.
    pub async fn resolve(&self, scope: FetchScope, body: &[u8]) -> Result<Bytes, AppError> {
        unique_keys(body).map_err(|reason| AppError::InvalidRequest { reason })?;
        let mut request: Map<String, Value> = serde_json::from_slice(body)
            .map_err(|_| invalid("the request body must be a JSON object"))?;
        let Some(document) = request.get("document") else {
            return Err(invalid("`document` is required"));
        };
        let (field, url) =
            document_url(document).map_err(|reason| AppError::InvalidRequest { reason })?;
        if is_inline(url) {
            return Ok(Bytes::copy_from_slice(body));
        }
        let address = Url::parse(url).map_err(|_| invalid("the document address is not a URL"))?;
        let fetched = self
            .fetcher
            .fetch(scope, &address, self.max_bytes)
            .await
            .map_err(|error| match error {
                FetchError::TooLarge => AppError::PayloadTooLarge {
                    limit_bytes: usize::try_from(self.max_bytes).unwrap_or(usize::MAX),
                },
                FetchError::Refused => invalid("the document address may not be fetched"),
                FetchError::Failed => invalid("the document could not be fetched"),
            })?;
        let media = media_of(fetched.content_type.as_deref(), &fetched.data)?;
        let inline = format!("data:{media};base64,{}", STANDARD.encode(&fetched.data));
        request.insert(
            "document".to_owned(),
            json!({ "type": field, (field): inline }),
        );
        serde_json::to_vec(&request)
            .map(Bytes::from)
            .map_err(|_| AppError::Internal("request encoding"))
    }
}

fn is_inline(url: &str) -> bool {
    url.trim_start().to_ascii_lowercase().starts_with("data:")
}

/// The media type a fetched document is sent as: the type its first bytes show, which must be
/// one the gateway takes and must agree with the type the server declared when it declared one.
fn media_of(declared: Option<&str>, data: &[u8]) -> Result<String, AppError> {
    let shown = std::iter::once(PDF)
        .chain(IMAGES)
        .find(|media| looks_like(media, data))
        .ok_or_else(|| invalid("the document is not a PDF or an image of a supported type"))?;
    let declared = declared
        .and_then(|value| value.split(';').next())
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty() && value != "application/octet-stream");
    match declared {
        Some(declared) if declared != shown => Err(invalid(
            "the document is not of the type its server declared",
        )),
        _ => Ok(shown.to_owned()),
    }
}
