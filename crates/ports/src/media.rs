//! What the media call families (images, audio, moderations, rerank, OCR, decisions, extraction) hand an adapter: the
//! requests as the gateway accepted them, with the facts the cost bound is derived from, and
//! the one derivation of those facts (design §8.18.3 A table).
//!
//! A multipart request is read whole under its route's size limit before it is admitted, so a
//! retry or a fallback sends the same bytes again. The staged request serializes as metadata only
//! (the name, type, size and digest of each file), which is what the cache key, the plugins and
//! the request log see; the bytes never enter a JSON document.

use std::fmt;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_domain::cost::bound::{BoundInputs, ImageTierBound};
use litellm_domain::ids::OrgId;
use litellm_domain::usage::{ImageQuality, ImageSize, ServiceUnit};
use litellm_protocol::{audio, images, moderations, ocr, rerank};
use rust_decimal::Decimal;
use serde::de::Error as _;
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use url::Url;

use crate::decisions::{DecisionsCall, ExtractionCall};
use crate::provider::{Protocol, Upload, UploadPart};

/// The highest bitrate an audio file can plausibly have (a 192 kHz, 32 bit, 8 channel PCM stream
/// is about 49 Mbit/s). A header duration that implies more is not trusted, since it would
/// understate the length of the audio the upstream bills.
const MAX_PLAUSIBLE_BITS_PER_SECOND: u64 = 64_000_000;

/// The value of an image tier the client left open or asked for as `auto`.
const AUTO: &str = "auto";

/// One file of a staged multipart request.
#[derive(Clone)]
pub struct StagedFile {
    pub field: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Bytes,
    /// The duration the container header declares, for audio.
    pub duration_seconds: Option<Decimal>,
    /// The pixel size the image header declares, for images.
    pub dimensions: Option<(u32, u32)>,
}

impl fmt::Debug for StagedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedFile")
            .field("field", &self.field)
            .field("bytes", &self.data.len())
            .finish_non_exhaustive()
    }
}

/// A multipart request as the endpoint serves it: its text fields as the protocol type, and its
/// files held in memory.
#[derive(Clone, Debug)]
pub struct Staged<F> {
    pub fields: F,
    pub files: Vec<StagedFile>,
}

impl<F> Staged<F> {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().fold(0u64, |total, file| {
            total.saturating_add(u64::try_from(file.data.len()).unwrap_or(u64::MAX))
        })
    }

    /// The request as an adapter sends it: every file a one-chunk body.
    pub fn into_upload(self) -> Upload<F> {
        Upload {
            fields: self.fields,
            files: self
                .files
                .into_iter()
                .map(|file| UploadPart {
                    field: file.field,
                    filename: file.filename,
                    content_type: file.content_type,
                    body: futures_util::stream::once(std::future::ready(Ok(file.data))).boxed(),
                })
                .collect(),
        }
    }
}

impl<F: Serialize> Serialize for Staged<F> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let serde_json::Value::Object(fields) =
            serde_json::to_value(&self.fields).map_err(serde::ser::Error::custom)?
        else {
            return Err(serde::ser::Error::custom("the fields are not an object"));
        };
        let files: Vec<serde_json::Value> = self
            .files
            .iter()
            .map(|file| {
                serde_json::json!({
                    "field": file.field,
                    "filename": file.filename,
                    "content_type": file.content_type,
                    "bytes": file.data.len(),
                    "sha256": hex::encode(Sha256::digest(&file.data)),
                    "duration_seconds": file.duration_seconds.map(|seconds| seconds.to_string()),
                    "dimensions": file.dimensions,
                })
            })
            .collect();
        let mut map = serializer.serialize_map(Some(fields.len().saturating_add(1)))?;
        for (key, value) in &fields {
            map.serialize_entry(key, value)?;
        }
        map.serialize_entry("__files", &files)?;
        map.end()
    }
}

impl<'de, F> Deserialize<'de> for Staged<F> {
    fn deserialize<D: Deserializer<'de>>(_: D) -> Result<Self, D::Error> {
        Err(D::Error::custom(
            "an upload cannot be rebuilt from its JSON form",
        ))
    }
}

fn file_count(files: &[StagedFile]) -> u64 {
    u64::try_from(files.len()).unwrap_or(u64::MAX)
}

/// The input of a speech request is counted in characters.
fn characters(text: &str) -> u64 {
    u64::try_from(text.chars().count()).unwrap_or(u64::MAX)
}

/// An OCR request with the page count its document is billed for, when it can be told.
#[derive(Clone, Debug)]
pub struct OcrCall {
    pub request: ocr::Request,
    /// The pages the request will be billed at most; `None` when the document does not say.
    pub pages: Option<u64>,
}

/// The request of one media call as the cost bound reads it.
#[derive(Clone, Debug)]
pub enum MediaBody {
    ImageGeneration(images::GenerateRequest),
    ImageEdit(Staged<images::EditRequest>),
    ImageVariation(Staged<images::VariationRequest>),
    Transcription(Staged<audio::TranscriptionRequest>),
    Translation(Staged<audio::TranslationRequest>),
    Speech(audio::SpeechRequest),
    Moderations(moderations::Request),
    Rerank(rerank::Request),
    Ocr(OcrCall),
    Decisions(DecisionsCall),
    Extraction(ExtractionCall),
}

impl MediaBody {
    pub fn protocol(&self) -> Protocol {
        match self {
            MediaBody::ImageGeneration(_) => Protocol::ImageGeneration,
            MediaBody::ImageEdit(_) => Protocol::ImageEdit,
            MediaBody::ImageVariation(_) => Protocol::ImageVariation,
            MediaBody::Transcription(_) => Protocol::Transcription,
            MediaBody::Translation(_) => Protocol::Translation,
            MediaBody::Speech(_) => Protocol::Speech,
            MediaBody::Moderations(_) => Protocol::Moderations,
            MediaBody::Rerank(_) => Protocol::Rerank,
            MediaBody::Ocr(_) => Protocol::Ocr,
            MediaBody::Decisions(_) => Protocol::Decisions,
            MediaBody::Extraction(_) => Protocol::Extraction,
        }
    }
}

/// The tier an image request prices at: the exact size and quality when both are named, the
/// highest tier of the model's price table when either is `auto` or left out (the client cannot
/// lower the reservation by saying less).
pub fn image_tier(size: Option<&str>, quality: Option<&str>) -> ImageTierBound {
    match (named(size), named(quality)) {
        (Some(size), Some(quality)) => {
            ImageTierBound::Exact(ImageSize::new(size), ImageQuality::new(quality))
        }
        _ => ImageTierBound::Auto,
    }
}

/// The `ImageCount` unit of the tier an image request names; a tier left open or asked for as
/// `auto` keeps the label `auto`.
pub fn image_unit(size: Option<&str>, quality: Option<&str>) -> ServiceUnit {
    fn label(value: Option<&str>) -> &str {
        value.filter(|value| !value.is_empty()).unwrap_or(AUTO)
    }
    ServiceUnit::ImageCount {
        size: ImageSize::new(label(size)),
        quality: ImageQuality::new(label(quality)),
    }
}

fn named(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.is_empty() && *value != AUTO)
}

/// `(width, height)` of a `WIDTHxHEIGHT` size, `None` for anything else.
pub fn pixels_of(size: &str) -> Option<(u32, u32)> {
    let (width, height) = size.split_once('x')?;
    Some((width.parse().ok()?, height.parse().ok()?))
}

/// The duration to bound an audio file with: the header's, unless it implies a bitrate no audio
/// has (then the header is not trusted and the bound falls back to the byte count).
pub fn trusted_duration(file: &StagedFile) -> Option<Decimal> {
    let seconds = file
        .duration_seconds
        .filter(|seconds| *seconds > Decimal::ZERO)?;
    let bits = Decimal::from(u64::try_from(file.data.len()).ok()?).checked_mul(Decimal::from(8))?;
    let implied = bits.checked_div(seconds)?;
    (implied <= Decimal::from(MAX_PLAUSIBLE_BITS_PER_SECOND)).then_some(seconds)
}

/// The audio facts of staged files: the headers' total duration when every file has a trusted
/// one, and the bytes the fallback bound is derived from.
pub fn audio_inputs(files: &[StagedFile], streaming: bool) -> BoundInputs {
    let bytes = files.iter().fold(0u64, |total, file| {
        total.saturating_add(u64::try_from(file.data.len()).unwrap_or(u64::MAX))
    });
    let seconds = files
        .iter()
        .map(trusted_duration)
        .try_fold(Decimal::ZERO, |total, seconds| total.checked_add(seconds?));
    BoundInputs {
        audio_seconds: seconds,
        audio_bytes: Some(bytes),
        streaming,
        ..BoundInputs::default()
    }
}

fn image_inputs(
    n: Option<u32>,
    size: Option<&str>,
    quality: Option<&str>,
    streaming: bool,
) -> BoundInputs {
    BoundInputs {
        image_n: Some(n.unwrap_or(1)),
        image_tier: Some(image_tier(size, quality)),
        image_pixels: named(size).and_then(pixels_of),
        streaming,
        ..BoundInputs::default()
    }
}

/// The facts the request itself fixes, which the adapter completes with its own declarations
/// (the longest audio the provider takes, the audio tokens a character makes, the pages a URL
/// document may have).
pub fn bound_inputs(body: &MediaBody) -> BoundInputs {
    match body {
        MediaBody::ImageGeneration(req) => image_inputs(
            req.n,
            req.size.as_deref(),
            req.quality.as_deref(),
            req.stream == Some(true),
        ),
        MediaBody::ImageEdit(staged) => BoundInputs {
            image_in_n: Some(file_count(&staged.files)),
            ..image_inputs(
                staged.fields.n,
                staged.fields.size.as_deref(),
                staged.fields.quality.as_deref(),
                staged.fields.stream == Some(true),
            )
        },
        MediaBody::ImageVariation(staged) => BoundInputs {
            image_in_n: Some(file_count(&staged.files)),
            ..image_inputs(
                staged.fields.n,
                staged.fields.size.as_deref(),
                Some("standard"),
                false,
            )
        },
        MediaBody::Transcription(staged) => {
            audio_inputs(&staged.files, staged.fields.stream == Some(true))
        }
        MediaBody::Translation(staged) => audio_inputs(&staged.files, false),
        MediaBody::Speech(req) => BoundInputs {
            tts_chars: Some(characters(&req.input)),
            streaming: req.stream_format.as_deref() == Some("sse"),
            audio_output: true,
            ..BoundInputs::default()
        },
        MediaBody::Moderations(_) => BoundInputs::default(),
        MediaBody::Rerank(req) => BoundInputs {
            queries: Some(1),
            rerank_documents: Some(u64::try_from(req.documents.len()).unwrap_or(u64::MAX)),
            ..BoundInputs::default()
        },
        MediaBody::Ocr(call) => BoundInputs {
            ocr_pages: call.pages,
            ..BoundInputs::default()
        },
        MediaBody::Decisions(call) => BoundInputs {
            image_in_n: Some(u64::try_from(call.request.input.images().len()).unwrap_or(u64::MAX)),
            ..BoundInputs::default()
        },
        MediaBody::Extraction(call) => BoundInputs {
            image_in_n: Some(u64::try_from(call.request.images.len()).unwrap_or(u64::MAX)),
            ..BoundInputs::default()
        },
    }
}

/// The pixels of the input images of an edit or a variation, which the adapter turns into input
/// tokens with its size table. `None` when a file's size cannot be read: the bound is then not
/// derivable and the adapter must refuse it.
pub fn input_pixels(files: &[StagedFile]) -> Option<u64> {
    files.iter().try_fold(0u64, |total, file| {
        let (width, height) = file.dimensions?;
        total.checked_add(u64::from(width).checked_mul(u64::from(height))?)
    })
}

/// A document the gateway fetched on a client's behalf.
#[derive(Debug, Clone)]
pub struct FetchedDocument {
    pub content_type: Option<String>,
    pub data: Bytes,
}

/// Why a document was not fetched; none of them carries the address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FetchError {
    #[error("the address may not be fetched")]
    Refused,
    #[error("the document is larger than the limit")]
    TooLarge,
    #[error("the document could not be fetched")]
    Failed,
}

/// Whose request a document is fetched for. The scope, not the caller of the fetcher, decides
/// which addresses may be reached: an organization's request never reaches an internal address,
/// whatever the platform allows itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchScope {
    Org(OrgId),
    Platform,
    /// A request that belongs to no organization, such as an unauthenticated metadata fetch the
    /// client named: the public-only policy of an organization applies.
    Anonymous,
}

/// Fetches a document a request names by URL, so that the upstream, which carries the gateway's
/// credentials, never sees the client's URL. An implementation applies the outbound URL policy
/// to the address and to every address it resolves to, follows no redirect and stops reading at
/// `max_bytes`. A `FetchScope::Org` fetch uses the public-only policy; only `FetchScope::Platform`
/// may use the platform's configured allowance for internal networks.
pub trait DocumentFetcher: Send + Sync {
    fn fetch<'a>(
        &'a self,
        scope: FetchScope,
        url: &'a Url,
        max_bytes: u64,
    ) -> BoxFuture<'a, Result<FetchedDocument, FetchError>>;
}
