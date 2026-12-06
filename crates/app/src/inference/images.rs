//! `POST /v1/images/generations`, `/edits` and `/variations` (design §8.18.3 A table): the
//! endpoints over the native `ImagesProvider`, the reading of an image header, and the usage a
//! response without usage settles on.
//!
//! An image call is never bridged (§7.5.4). A stream's content events are the partial images; a
//! stream cut after `P` of them settles on `P` images of the requested tier.

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::billing::PartialEvidence;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::money::Quantity;
use litellm_domain::router::commit::EventKind;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::media::{MediaBody, Staged, image_unit};
use litellm_ports::provider::{
    Call, CallResult, FrozenBody, ImageStreamEvent, Outcome, Protocol, ProviderPorts,
};
use litellm_protocol::images::{EditRequest, GenerateRequest, Response, VariationRequest};
use serde_json::json;

use super::embeddings::Never;
use super::media::{
    never_streams, no_output_cap, prepare_media, refuse_references, unmetered, upload_call,
    user_identities,
};
use super::{CallEndpoint, InferenceConfig, PipelineServices, Prepared};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;

/// The most images one call may ask for (the OpenAI contract).
const MAX_IMAGES: u32 = 10;

/// The most partial images one stream may ask for (the OpenAI contract: 0 to 3).
const MAX_PARTIAL_IMAGES: u32 = 3;

/// The model that serves the variations endpoint when the request names none.
pub const DEFAULT_VARIATION_MODEL: &str = "dall-e-2";

/// Fields whose text the upstream only reads.
const PROSE: [&str; 3] = ["prompt", "user", "safety_identifier"];

/// `(width, height)` of an image from its header; `None` when the header does not say or the
/// extension is not an image type the gateway takes.
pub fn dimensions(extension: &str, data: &[u8]) -> Option<(u32, u32)> {
    let found = match extension {
        "png" => png(data),
        "gif" => gif(data),
        "jpg" | "jpeg" => jpeg(data),
        "webp" => webp(data),
        _ => None,
    };
    found.filter(|(width, height)| *width > 0 && *height > 0)
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(
        data.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn le16(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from(u16::from_le_bytes(
        data.get(at..at.checked_add(2)?)?.try_into().ok()?,
    )))
}

fn le24(data: &[u8], at: usize) -> Option<u32> {
    let &[low, mid, high] = data.get(at..at.checked_add(3)?)? else {
        return None;
    };
    Some(u32::from(low) | (u32::from(mid) << 8) | (u32::from(high) << 16))
}

fn png(data: &[u8]) -> Option<(u32, u32)> {
    (data.get(12..16)? == b"IHDR").then_some(())?;
    Some((be32(data, 16)?, be32(data, 20)?))
}

fn gif(data: &[u8]) -> Option<(u32, u32)> {
    Some((le16(data, 6)?, le16(data, 8)?))
}

fn jpeg(data: &[u8]) -> Option<(u32, u32)> {
    let mut at = 2usize;
    while at < data.len() {
        if *data.get(at)? != 0xFF {
            return None;
        }
        let marker = *data.get(at.checked_add(1)?)?;
        match marker {
            0xFF => at = at.checked_add(1)?,
            0x01 | 0xD0..=0xD9 => at = at.checked_add(2)?,
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                let height = u32::from(u16::from_be_bytes(
                    data.get(at.checked_add(5)?..at.checked_add(7)?)?
                        .try_into()
                        .ok()?,
                ));
                let width = u32::from(u16::from_be_bytes(
                    data.get(at.checked_add(7)?..at.checked_add(9)?)?
                        .try_into()
                        .ok()?,
                ));
                return Some((width, height));
            }
            _ => {
                let length = u32::from(u16::from_be_bytes(
                    data.get(at.checked_add(2)?..at.checked_add(4)?)?
                        .try_into()
                        .ok()?,
                ));
                at = at
                    .checked_add(2)?
                    .checked_add(usize::try_from(length).ok()?)?;
            }
        }
    }
    None
}

fn webp(data: &[u8]) -> Option<(u32, u32)> {
    let chunk = data.get(12..16)?;
    match chunk {
        b"VP8 " => {
            (data.get(23..26)? == [0x9D, 0x01, 0x2A]).then_some(())?;
            Some((le16(data, 26)? & 0x3FFF, le16(data, 28)? & 0x3FFF))
        }
        b"VP8L" => {
            (*data.get(20)? == 0x2F).then_some(())?;
            let bits = u32::from_le_bytes(data.get(21..25)?.try_into().ok()?);
            Some((
                (bits & 0x3FFF).checked_add(1)?,
                ((bits >> 14) & 0x3FFF).checked_add(1)?,
            ))
        }
        b"VP8X" => Some((
            le24(data, 24)?.checked_add(1)?,
            le24(data, 27)?.checked_add(1)?,
        )),
        _ => None,
    }
}

/// `images` images of the tier the request named, as a usage the gateway estimated itself.
fn counted(images: u64, size: Option<&str>, quality: Option<&str>) -> Usage {
    Usage {
        service: [(image_unit(size, quality), Quantity::from_u64(images))]
            .into_iter()
            .collect(),
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    }
}

/// The usage a response settles on: the upstream's when it names anything to price, otherwise
/// the images the response actually carries at the requested tier (settlement basis E).
fn settled_usage(
    usage: Usage,
    response: &Response,
    size: Option<&str>,
    quality: Option<&str>,
) -> Usage {
    if unmetered(&usage) {
        counted(
            u64::try_from(response.data.len()).unwrap_or(u64::MAX),
            size,
            quality,
        )
    } else {
        usage
    }
}

fn check_count(n: Option<u32>) -> Result<(), String> {
    match n {
        Some(0) => Err("`n` must be at least 1".to_owned()),
        Some(n) if n > MAX_IMAGES => Err(format!("`n` is at most {MAX_IMAGES}")),
        _ => Ok(()),
    }
}

fn check_partial(partial: Option<u32>) -> Result<(), String> {
    match partial {
        Some(count) if count > MAX_PARTIAL_IMAGES => {
            Err(format!("`partial_images` is at most {MAX_PARTIAL_IMAGES}"))
        }
        _ => Ok(()),
    }
}

fn mock_images(n: Option<u32>, created: u64) -> Result<Response, serde_json::Error> {
    serde_json::from_value(json!({
        "created": created,
        "data": (0..n.unwrap_or(1)).map(|_| json!({ "b64_json": "" })).collect::<Vec<_>>(),
    }))
}

fn event_kind(event: &ImageStreamEvent) -> &str {
    match event {
        ImageStreamEvent::Partial(partial) => &partial.kind,
        ImageStreamEvent::Completed(completed) => &completed.kind,
    }
}

fn image_events(prefix: &str) -> Result<Vec<ImageStreamEvent>, serde_json::Error> {
    let completed: litellm_protocol::images::CompletedEvent = serde_json::from_value(json!({
        "type": format!("{prefix}.completed"),
        "b64_json": "",
    }))?;
    Ok(vec![ImageStreamEvent::Completed(completed)])
}

/// What a streaming image endpoint shares: the chunk members and the cut-stream rule.
macro_rules! image_stream {
    ($req:ty, $prefix:literal, $tier:expr) => {
        const UNIT_BILLED: bool = true;

        fn kind(_: &ImageStreamEvent) -> EventKind {
            EventKind::Content
        }

        fn event_name(chunk: &ImageStreamEvent) -> Option<String> {
            Some(event_kind(chunk).to_owned())
        }

        fn generated_text(_: &ImageStreamEvent, _: &mut String) {}

        fn observed_input(_: &ImageStreamEvent) -> Option<u64> {
            None
        }

        fn requested_usage(_: &$req) -> bool {
            true
        }

        fn inject_usage(_: &mut $req) {}

        fn strip_usage(chunk: ImageStreamEvent) -> Option<ImageStreamEvent> {
            Some(chunk)
        }

        fn forwarded_units(chunk: &ImageStreamEvent) -> u64 {
            u64::from(matches!(chunk, ImageStreamEvent::Partial(_)))
        }

        fn partial_usage(req: &$req, evidence: &PartialEvidence, _: u64) -> Option<Usage> {
            let (size, quality): (Option<&str>, Option<&str>) = $tier(req);
            Some(if evidence.forwarded_output == 0 {
                Usage::estimated()
            } else {
                counted(evidence.forwarded_output, size, quality)
            })
        }

        fn mock_chunks(
            _: &str,
            _: &MockControls,
            _: &str,
            _: u64,
        ) -> Result<Vec<ImageStreamEvent>, serde_json::Error> {
            image_events($prefix)
        }
    };
}

fn generate_tier(req: &GenerateRequest) -> (Option<&str>, Option<&str>) {
    (req.size.as_deref(), req.quality.as_deref())
}

fn edit_tier(req: &Staged<EditRequest>) -> (Option<&str>, Option<&str>) {
    (req.fields.size.as_deref(), req.fields.quality.as_deref())
}

pub struct ImageGenerationEndpoint;

impl CallEndpoint for ImageGenerationEndpoint {
    type Req = GenerateRequest;
    type Resp = Response;
    type Chunk = ImageStreamEvent;
    const PROTOCOL: Protocol = Protocol::ImageGeneration;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;
    const STRICT_BODY: bool = true;

    no_output_cap!(GenerateRequest);
    image_stream!(GenerateRequest, "image_generation", generate_tier);

    fn unknown_keys(req: &GenerateRequest) -> Vec<String> {
        super::extra_gate::top_level(&req.extra)
    }

    fn top_extra(req: &mut GenerateRequest) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &GenerateRequest) -> &str {
        &req.model
    }

    fn n(req: &GenerateRequest) -> u32 {
        req.n.unwrap_or(1)
    }

    fn stream(req: &GenerateRequest) -> bool {
        req.stream == Some(true)
    }

    fn frozen_body(req: &GenerateRequest) -> FrozenBody {
        FrozenBody::Media(MediaBody::ImageGeneration(req.clone()))
    }

    fn identities(req: &GenerateRequest) -> RequestIdentities {
        RequestIdentities {
            safety_identifier: req.safety_identifier.clone(),
            ..user_identities(req.user.as_ref())
        }
    }

    fn prefix_messages(_: &GenerateRequest) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &GenerateRequest) -> String {
        req.prompt.clone()
    }

    fn check(req: &GenerateRequest, _: &InferenceConfig) -> Result<(), String> {
        check_count(req.n)?;
        check_partial(req.partial_images)?;
        refuse_references(req, &PROSE)
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: GenerateRequest,
    ) -> futures_util::future::BoxFuture<'a, Result<Prepared<GenerateRequest>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Images)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, GenerateRequest>,
    ) -> Option<CallResult<'a, Response, ImageStreamEvent>> {
        let (size, quality) = (call.request.size.clone(), call.request.quality.clone());
        ports.families.images.as_ref().map(|port| {
            let pending = port.generate(call);
            let result: CallResult<'a, Response, ImageStreamEvent> = Box::pin(async move {
                Ok(match pending.await? {
                    Outcome::Complete(response, usage) => {
                        let usage =
                            settled_usage(usage, &response, size.as_deref(), quality.as_deref());
                        Outcome::Complete(response, usage)
                    }
                    stream @ Outcome::Stream(_) => stream,
                })
            });
            result
        })
    }

    fn mock_response(
        req: &GenerateRequest,
        _: &str,
        _: &MockControls,
        _: &str,
        created: u64,
    ) -> Result<Response, serde_json::Error> {
        mock_images(req.n, created)
    }
}

pub struct ImageEditEndpoint;

impl CallEndpoint for ImageEditEndpoint {
    type Req = Staged<EditRequest>;
    type Resp = Response;
    type Chunk = ImageStreamEvent;
    const PROTOCOL: Protocol = Protocol::ImageEdit;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;

    no_output_cap!(Staged<EditRequest>);
    image_stream!(Staged<EditRequest>, "image_edit", edit_tier);

    fn unknown_keys(req: &Staged<EditRequest>) -> Vec<String> {
        super::extra_gate::top_level(&req.fields.extra)
    }

    fn top_extra(req: &mut Staged<EditRequest>) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.fields.extra)
    }

    fn model(req: &Staged<EditRequest>) -> &str {
        &req.fields.model
    }

    fn n(req: &Staged<EditRequest>) -> u32 {
        req.fields.n.unwrap_or(1)
    }

    fn stream(req: &Staged<EditRequest>) -> bool {
        req.fields.stream == Some(true)
    }

    fn frozen_body(req: &Staged<EditRequest>) -> FrozenBody {
        FrozenBody::Media(MediaBody::ImageEdit(req.clone()))
    }

    fn identities(req: &Staged<EditRequest>) -> RequestIdentities {
        RequestIdentities {
            safety_identifier: req.fields.safety_identifier.clone(),
            ..user_identities(req.fields.user.as_ref())
        }
    }

    fn prefix_messages(_: &Staged<EditRequest>) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &Staged<EditRequest>) -> String {
        req.fields.prompt.clone()
    }

    fn check(req: &Staged<EditRequest>, _: &InferenceConfig) -> Result<(), String> {
        check_count(req.fields.n)?;
        check_partial(req.fields.partial_images)?;
        refuse_references(&req.fields, &PROSE)
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: Staged<EditRequest>,
    ) -> futures_util::future::BoxFuture<'a, Result<Prepared<Staged<EditRequest>>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Images)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Staged<EditRequest>>,
    ) -> Option<CallResult<'a, Response, ImageStreamEvent>> {
        let (size, quality) = (
            call.request.fields.size.clone(),
            call.request.fields.quality.clone(),
        );
        ports.families.images.as_ref().map(|port| {
            let pending = port.edit(upload_call(call));
            let result: CallResult<'a, Response, ImageStreamEvent> = Box::pin(async move {
                Ok(match pending.await? {
                    Outcome::Complete(response, usage) => {
                        let usage =
                            settled_usage(usage, &response, size.as_deref(), quality.as_deref());
                        Outcome::Complete(response, usage)
                    }
                    stream @ Outcome::Stream(_) => stream,
                })
            });
            result
        })
    }

    fn mock_response(
        req: &Staged<EditRequest>,
        _: &str,
        _: &MockControls,
        _: &str,
        created: u64,
    ) -> Result<Response, serde_json::Error> {
        mock_images(req.fields.n, created)
    }
}

pub struct ImageVariationEndpoint;

impl CallEndpoint for ImageVariationEndpoint {
    type Req = Staged<VariationRequest>;
    type Resp = Response;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::ImageVariation;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;

    no_output_cap!(Staged<VariationRequest>);
    never_streams!(Staged<VariationRequest>);

    fn unknown_keys(req: &Staged<VariationRequest>) -> Vec<String> {
        super::extra_gate::top_level(&req.fields.extra)
    }

    fn top_extra(req: &mut Staged<VariationRequest>) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.fields.extra)
    }

    fn model(req: &Staged<VariationRequest>) -> &str {
        req.fields
            .model
            .as_deref()
            .unwrap_or(DEFAULT_VARIATION_MODEL)
    }

    fn n(req: &Staged<VariationRequest>) -> u32 {
        req.fields.n.unwrap_or(1)
    }

    fn frozen_body(req: &Staged<VariationRequest>) -> FrozenBody {
        FrozenBody::Media(MediaBody::ImageVariation(req.clone()))
    }

    fn identities(req: &Staged<VariationRequest>) -> RequestIdentities {
        user_identities(req.fields.user.as_ref())
    }

    fn prefix_messages(_: &Staged<VariationRequest>) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(_: &Staged<VariationRequest>) -> String {
        String::new()
    }

    fn check(req: &Staged<VariationRequest>, _: &InferenceConfig) -> Result<(), String> {
        check_count(req.fields.n)?;
        refuse_references(&req.fields, &PROSE)
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: Staged<VariationRequest>,
    ) -> futures_util::future::BoxFuture<'a, Result<Prepared<Staged<VariationRequest>>, AppError>>
    {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Images)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Staged<VariationRequest>>,
    ) -> Option<CallResult<'a, Response, Never>> {
        let (size, quality) = (call.request.fields.size.clone(), None::<String>);
        ports.families.images.as_ref().map(|port| {
            let pending = port.variation(upload_call(call));
            let result: CallResult<'a, Response, Never> = Box::pin(async move {
                let (response, usage) = pending.await?;
                let usage = settled_usage(usage, &response, size.as_deref(), quality.as_deref());
                Ok(Outcome::Complete(response, usage))
            });
            result
        })
    }

    fn mock_response(
        req: &Staged<VariationRequest>,
        _: &str,
        _: &MockControls,
        _: &str,
        created: u64,
    ) -> Result<Response, serde_json::Error> {
        mock_images(req.fields.n, created)
    }
}
