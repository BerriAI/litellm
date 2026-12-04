//! What every entry that accepts file bytes shares (design §8.18.2): the body limit table, the
//! validation of file names, types and content, and the tee that feeds one file to every
//! upstream while it arrives.
//!
//! Nothing here trusts the client. A declared `Content-Length` only lets an oversized upload be
//! refused early, the bound that holds is the count of the bytes that arrive. A file name is
//! never used as a path. A type is accepted only when the name, the declared type and the first
//! bytes agree.

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::{BoxFuture, join_all};
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use litellm_domain::authz::{Role, RoleScope, Subject};
use litellm_domain::ids::DeploymentId;
pub use litellm_ports::upload::{BodyError, BodyStream};
use litellm_ports::upload::{
    CHANNEL_CHUNKS, FileBody, TEXT_FIELDS_BYTES, UploadError, UploadLimits,
};
use tokio::sync::mpsc;

use crate::error::AppError;

const MIB: u64 = 1024 * 1024;
const FRAMING_PER_PART: u64 = 16 * 1024;
const MAX_TEXT_PARTS: usize = 32;
const SNIFF_WINDOW: usize = 4096;
const MAX_FILENAME_CHARS: usize = 255;

/// The routes that accept file bytes, each with its own row of the limit table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UploadRoute {
    FilesCreate,
    FilesBatch,
    AudioTranscription,
    AudioTranslation,
    ImageEdit,
    ImageVariation,
    Ocr,
    RagIngest,
    Videos,
    ContainerFiles,
    VectorStoreFiles,
    Passthrough,
}

impl UploadRoute {
    pub const ALL: [UploadRoute; 12] = [
        UploadRoute::FilesCreate,
        UploadRoute::FilesBatch,
        UploadRoute::AudioTranscription,
        UploadRoute::AudioTranslation,
        UploadRoute::ImageEdit,
        UploadRoute::ImageVariation,
        UploadRoute::Ocr,
        UploadRoute::RagIngest,
        UploadRoute::Videos,
        UploadRoute::ContainerFiles,
        UploadRoute::VectorStoreFiles,
        UploadRoute::Passthrough,
    ];

    fn default_limit(self) -> RouteLimit {
        match self {
            UploadRoute::FilesCreate
            | UploadRoute::ContainerFiles
            | UploadRoute::VectorStoreFiles => RouteLimit::one(512 * MIB),
            UploadRoute::FilesBatch => RouteLimit {
                max_lines: Some(50_000),
                ..RouteLimit::one(200 * MIB)
            },
            UploadRoute::AudioTranscription | UploadRoute::AudioTranslation => {
                RouteLimit::one(25 * MIB)
            }
            UploadRoute::ImageEdit | UploadRoute::ImageVariation => RouteLimit {
                file_bytes: 50 * MIB,
                total_file_bytes: 100 * MIB,
                max_files: 17,
                max_lines: None,
            },
            UploadRoute::Ocr => RouteLimit::one(50 * MIB),
            UploadRoute::RagIngest => RouteLimit::one(512 * MIB),
            UploadRoute::Videos => RouteLimit {
                file_bytes: 100 * MIB,
                total_file_bytes: 100 * MIB,
                max_files: 2,
                max_lines: None,
            },
            UploadRoute::Passthrough => RouteLimit::one(32 * MIB),
        }
    }

    /// The part names the route accepts: text fields, then file fields.
    pub fn part_names(self) -> (&'static [&'static str], &'static [&'static str]) {
        match self {
            UploadRoute::FilesCreate | UploadRoute::FilesBatch => (
                &[
                    "purpose",
                    "expires_after[anchor]",
                    "expires_after[seconds]",
                    "target_model_names",
                ],
                &["file"],
            ),
            UploadRoute::AudioTranscription | UploadRoute::AudioTranslation => (
                &[
                    "model",
                    "language",
                    "prompt",
                    "response_format",
                    "temperature",
                    "timestamp_granularities[]",
                    "stream",
                ],
                &["file"],
            ),
            UploadRoute::ImageEdit | UploadRoute::ImageVariation => (
                &[
                    "model",
                    "prompt",
                    "n",
                    "size",
                    "quality",
                    "response_format",
                    "background",
                    "output_format",
                    "user",
                ],
                &["image", "image[]", "mask"],
            ),
            UploadRoute::Ocr => (&["model", "purpose"], &["file"]),
            UploadRoute::RagIngest => (&["request"], &["file"]),
            UploadRoute::Videos => (
                &["model", "prompt", "seconds", "size", "name"],
                &["input_reference", "video"],
            ),
            UploadRoute::ContainerFiles => (&["purpose"], &["file"]),
            UploadRoute::VectorStoreFiles => (&["purpose", "chunking_strategy"], &["file"]),
            UploadRoute::Passthrough => (&[], &[]),
        }
    }

    /// The kinds of file the route accepts.
    pub fn kinds(self) -> &'static [FileKind] {
        match self {
            UploadRoute::FilesCreate | UploadRoute::FilesBatch => &[
                FileKind::Text,
                FileKind::Document,
                FileKind::Image,
                FileKind::Audio,
                FileKind::Video,
            ],
            UploadRoute::AudioTranscription | UploadRoute::AudioTranslation => {
                &[FileKind::Audio, FileKind::Video]
            }
            UploadRoute::ImageEdit | UploadRoute::ImageVariation => &[FileKind::Image],
            UploadRoute::Ocr | UploadRoute::RagIngest => {
                &[FileKind::Text, FileKind::Document, FileKind::Image]
            }
            UploadRoute::Videos => &[FileKind::Image, FileKind::Video],
            UploadRoute::ContainerFiles | UploadRoute::VectorStoreFiles => {
                &[FileKind::Text, FileKind::Document]
            }
            UploadRoute::Passthrough => &[],
        }
    }
}

/// What one route accepts of file bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteLimit {
    /// One file.
    pub file_bytes: u64,
    /// All files of one request together.
    pub total_file_bytes: u64,
    pub max_files: usize,
    /// Lines of a JSONL file, for the routes that parse one.
    pub max_lines: Option<u64>,
}

impl RouteLimit {
    fn one(bytes: u64) -> RouteLimit {
        RouteLimit {
            file_bytes: bytes,
            total_file_bytes: bytes,
            max_files: 1,
            max_lines: None,
        }
    }

    /// The same shape with one file limited to `bytes`; the total keeps its ratio to one file.
    fn with_file_bytes(self, bytes: u64) -> RouteLimit {
        let ratio = (self.total_file_bytes / self.file_bytes.max(1)).max(1);
        RouteLimit {
            file_bytes: bytes,
            total_file_bytes: bytes.saturating_mul(ratio),
            ..self
        }
    }
}

/// A limit change that is not allowed to this actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LimitChangeError {
    #[error("raising a body limit needs the platform administrator role")]
    NeedsPlatformAdmin,
    #[error("a body limit cannot be zero")]
    Zero,
}

/// The body limit table (design §8.18.2). A route can be limited lower by anyone who administers
/// it and raised only by a platform administrator; a team can lower the limit of its own callers
/// and never raise it.
#[derive(Debug, Clone)]
pub struct BodyLimits {
    routes: BTreeMap<UploadRoute, RouteLimit>,
    /// JSON inference requests, read whole.
    pub json_bytes: u64,
    /// One WebSocket frame.
    pub ws_frame_bytes: u64,
    /// Longest an upload body may stay silent.
    pub idle_timeout: Duration,
    /// Longest an upload body may take to arrive.
    pub total_timeout: Duration,
}

impl Default for BodyLimits {
    fn default() -> BodyLimits {
        BodyLimits {
            routes: UploadRoute::ALL
                .into_iter()
                .map(|route| (route, route.default_limit()))
                .collect(),
            json_bytes: 32 * MIB,
            ws_frame_bytes: 15 * MIB,
            idle_timeout: Duration::from_secs(30),
            total_timeout: Duration::from_secs(3600),
        }
    }
}

impl BodyLimits {
    /// The limit of `route` for a caller whose team caps it at `team_cap` bytes per file, if it
    /// does. A cap above the route's limit changes nothing.
    pub fn resolve(&self, route: UploadRoute, team_cap: Option<u64>) -> RouteLimit {
        let limit = self
            .routes
            .get(&route)
            .copied()
            .unwrap_or_else(|| route.default_limit());
        match team_cap {
            Some(cap) if cap < limit.file_bytes => limit.with_file_bytes(cap),
            _ => limit,
        }
    }

    /// Sets the per-file limit of `route`. Lowering it is open to any caller of this function,
    /// raising it above the table's default needs a platform administrator.
    pub fn set_route(
        &mut self,
        actor: &Subject,
        route: UploadRoute,
        file_bytes: u64,
    ) -> Result<(), LimitChangeError> {
        if file_bytes == 0 {
            return Err(LimitChangeError::Zero);
        }
        if file_bytes > route.default_limit().file_bytes && !is_platform_admin(actor) {
            return Err(LimitChangeError::NeedsPlatformAdmin);
        }
        let limit = route.default_limit().with_file_bytes(file_bytes);
        self.routes.insert(route, limit);
        Ok(())
    }

    /// The bounds the parser enforces for `route`: the body is the files, the text fields and the
    /// framing of every part.
    pub fn upload_limits(&self, route: UploadRoute, team_cap: Option<u64>) -> UploadLimits {
        let limit = self.resolve(route, team_cap);
        let (text_fields, file_fields) = route.part_names();
        let parts = limit.max_files.saturating_add(MAX_TEXT_PARTS);
        let framing = FRAMING_PER_PART.saturating_mul(u64::try_from(parts).unwrap_or(u64::MAX));
        UploadLimits {
            max_body_bytes: limit
                .total_file_bytes
                .saturating_add(u64::try_from(TEXT_FIELDS_BYTES).unwrap_or(u64::MAX))
                .saturating_add(framing),
            max_file_bytes: limit.file_bytes,
            max_text_bytes: TEXT_FIELDS_BYTES,
            max_parts: parts,
            max_files: limit.max_files,
            idle_timeout: self.idle_timeout,
            total_timeout: self.total_timeout,
            text_fields,
            file_fields,
        }
    }
}

fn is_platform_admin(actor: &Subject) -> bool {
    actor
        .grants
        .iter()
        .any(|grant| grant.role == Role::PlatformAdmin && grant.scope == RoleScope::Platform)
}

/// What a client may be told of an upload that was refused.
impl From<UploadError> for AppError {
    fn from(error: UploadError) -> AppError {
        match error {
            UploadError::TooLarge { limit_bytes } => AppError::PayloadTooLarge {
                limit_bytes: usize::try_from(limit_bytes).unwrap_or(usize::MAX),
            },
            UploadError::TextTooLarge { limit_bytes } => AppError::PayloadTooLarge { limit_bytes },
            UploadError::Timeout => AppError::BodyTimeout,
            UploadError::UnsupportedMedia => AppError::UnsupportedMediaType,
            UploadError::TooManyParts { .. } | UploadError::TooManyFiles { .. } => {
                AppError::InvalidRequest {
                    reason: "the upload has too many parts".to_owned(),
                }
            }
            UploadError::Malformed => AppError::InvalidRequest {
                reason: "the body is not a well-formed multipart/form-data upload".to_owned(),
            },
            UploadError::PartNotAllowed => AppError::InvalidRequest {
                reason: "the upload has a part that is not accepted here".to_owned(),
            },
            UploadError::OutOfOrder => AppError::InvalidRequest {
                reason: "text fields must come before the file".to_owned(),
            },
            UploadError::Read => AppError::InvalidRequest {
                reason: "the request body could not be read".to_owned(),
            },
        }
    }
}

/// Why a stream ended before its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CapError {
    #[error("the body exceeds the limit of {limit_bytes} bytes")]
    TooLarge { limit_bytes: u64 },
    #[error(transparent)]
    Body(#[from] BodyError),
}

impl From<CapError> for AppError {
    fn from(error: CapError) -> AppError {
        match error {
            CapError::TooLarge { limit_bytes } => AppError::PayloadTooLarge {
                limit_bytes: usize::try_from(limit_bytes).unwrap_or(usize::MAX),
            },
            CapError::Body(_) => AppError::InvalidRequest {
                reason: "the request body could not be read".to_owned(),
            },
        }
    }
}

/// `body` that ends with [`CapError::TooLarge`] at the first byte over `limit`, and is refused
/// before it is read when `declared` already exceeds it. The way every route that forwards a body
/// it does not parse (a passthrough) holds its limit.
pub fn cap_stream(
    body: BodyStream,
    limit: u64,
    declared: Option<u64>,
) -> Result<impl Stream<Item = Result<Bytes, CapError>> + Send, CapError> {
    if declared.is_some_and(|length| length > limit) {
        return Err(CapError::TooLarge { limit_bytes: limit });
    }
    Ok(stream::unfold(
        (body, 0_u64, false),
        move |(mut body, read, done)| async move {
            if done {
                return None;
            }
            match body.next().await? {
                Ok(chunk) => {
                    let read = read.saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
                    if read > limit {
                        return Some((
                            Err(CapError::TooLarge { limit_bytes: limit }),
                            (body, read, true),
                        ));
                    }
                    Some((Ok(chunk), (body, read, false)))
                }
                Err(error) => Some((Err(CapError::Body(error)), (body, read, true))),
            }
        },
    ))
}

/// The classes of file the gateway accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    Text,
    Document,
    Image,
    Audio,
    Video,
}

/// What the first bytes of a file of an extension must look like.
#[derive(Debug, Clone, Copy)]
enum Sniff {
    Text,
    Prefix(&'static [&'static [u8]]),
    FtypAt4,
    Riff(&'static [u8; 4]),
}

struct ExtRule {
    ext: &'static str,
    kind: FileKind,
    types: &'static [&'static str],
    sniff: Sniff,
}

const GENERIC: &str = "application/octet-stream";

const RULES: &[ExtRule] = &[
    ExtRule {
        ext: "jsonl",
        kind: FileKind::Text,
        types: &[
            "application/jsonl",
            "application/x-ndjson",
            "application/json",
            "text/plain",
        ],
        sniff: Sniff::Text,
    },
    ExtRule {
        ext: "json",
        kind: FileKind::Text,
        types: &["application/json", "text/plain"],
        sniff: Sniff::Text,
    },
    ExtRule {
        ext: "txt",
        kind: FileKind::Text,
        types: &["text/plain"],
        sniff: Sniff::Text,
    },
    ExtRule {
        ext: "md",
        kind: FileKind::Text,
        types: &["text/markdown", "text/plain"],
        sniff: Sniff::Text,
    },
    ExtRule {
        ext: "csv",
        kind: FileKind::Text,
        types: &["text/csv", "application/csv", "text/plain"],
        sniff: Sniff::Text,
    },
    ExtRule {
        ext: "html",
        kind: FileKind::Text,
        types: &["text/html", "text/plain"],
        sniff: Sniff::Text,
    },
    ExtRule {
        ext: "pdf",
        kind: FileKind::Document,
        types: &["application/pdf"],
        sniff: Sniff::Prefix(&[b"%PDF-"]),
    },
    ExtRule {
        ext: "docx",
        kind: FileKind::Document,
        types: &["application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
        sniff: Sniff::Prefix(&[b"PK\x03\x04"]),
    },
    ExtRule {
        ext: "pptx",
        kind: FileKind::Document,
        types: &["application/vnd.openxmlformats-officedocument.presentationml.presentation"],
        sniff: Sniff::Prefix(&[b"PK\x03\x04"]),
    },
    ExtRule {
        ext: "xlsx",
        kind: FileKind::Document,
        types: &["application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"],
        sniff: Sniff::Prefix(&[b"PK\x03\x04"]),
    },
    ExtRule {
        ext: "png",
        kind: FileKind::Image,
        types: &["image/png"],
        sniff: Sniff::Prefix(&[b"\x89PNG\r\n\x1a\n"]),
    },
    ExtRule {
        ext: "jpg",
        kind: FileKind::Image,
        types: &["image/jpeg"],
        sniff: Sniff::Prefix(&[b"\xff\xd8\xff"]),
    },
    ExtRule {
        ext: "jpeg",
        kind: FileKind::Image,
        types: &["image/jpeg"],
        sniff: Sniff::Prefix(&[b"\xff\xd8\xff"]),
    },
    ExtRule {
        ext: "gif",
        kind: FileKind::Image,
        types: &["image/gif"],
        sniff: Sniff::Prefix(&[b"GIF87a", b"GIF89a"]),
    },
    ExtRule {
        ext: "webp",
        kind: FileKind::Image,
        types: &["image/webp"],
        sniff: Sniff::Riff(b"WEBP"),
    },
    ExtRule {
        ext: "mp3",
        kind: FileKind::Audio,
        types: &["audio/mpeg", "audio/mp3"],
        sniff: Sniff::Prefix(&[b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"]),
    },
    ExtRule {
        ext: "mpga",
        kind: FileKind::Audio,
        types: &["audio/mpeg"],
        sniff: Sniff::Prefix(&[b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"]),
    },
    ExtRule {
        ext: "wav",
        kind: FileKind::Audio,
        types: &["audio/wav", "audio/x-wav", "audio/wave"],
        sniff: Sniff::Riff(b"WAVE"),
    },
    ExtRule {
        ext: "flac",
        kind: FileKind::Audio,
        types: &["audio/flac", "audio/x-flac"],
        sniff: Sniff::Prefix(&[b"fLaC"]),
    },
    ExtRule {
        ext: "ogg",
        kind: FileKind::Audio,
        types: &["audio/ogg", "application/ogg"],
        sniff: Sniff::Prefix(&[b"OggS"]),
    },
    ExtRule {
        ext: "m4a",
        kind: FileKind::Audio,
        types: &["audio/mp4", "audio/m4a", "audio/x-m4a"],
        sniff: Sniff::FtypAt4,
    },
    ExtRule {
        ext: "mp4",
        kind: FileKind::Video,
        types: &["video/mp4", "audio/mp4"],
        sniff: Sniff::FtypAt4,
    },
    ExtRule {
        ext: "webm",
        kind: FileKind::Video,
        types: &["video/webm", "audio/webm"],
        sniff: Sniff::Prefix(&[b"\x1a\x45\xdf\xa3"]),
    },
];

const RESERVED_DEVICE_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

const EXECUTABLE_SEGMENTS: [&str; 22] = [
    "exe", "dll", "sh", "bat", "cmd", "com", "scr", "js", "vbs", "php", "jsp", "py", "pl", "rb",
    "jar", "msi", "ps1", "app", "dmg", "so", "dylib", "bin",
];

/// A file name that passed the checks. It is kept as metadata and sent upstream as a name, and is
/// never used to address anything on the gateway's own file system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeFilename(String);

impl SafeFilename {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn name_char_allowed(previous_alphanumeric: bool, c: char) -> bool {
    c.is_alphanumeric()
        || matches!(c, '.' | '-' | '_' | ' ' | '(' | ')' | '[' | ']' | '+' | ',')
        || (previous_alphanumeric && ('\u{300}'..='\u{36F}').contains(&c))
}

fn safe_name(raw: &str) -> Result<SafeFilename, UploadError> {
    let chars = raw.chars().count();
    if chars == 0 || chars > MAX_FILENAME_CHARS || raw.len() > MAX_FILENAME_CHARS * 4 {
        return Err(UploadError::UnsupportedMedia);
    }
    let mut previous_alphanumeric = false;
    for c in raw.chars() {
        if !name_char_allowed(previous_alphanumeric, c) {
            return Err(UploadError::UnsupportedMedia);
        }
        previous_alphanumeric = c.is_alphanumeric();
    }
    let edge = |c: char| c == '.' || c == ' ';
    if raw.starts_with(edge) || raw.ends_with(edge) || raw.contains("..") {
        return Err(UploadError::UnsupportedMedia);
    }
    let stem = raw
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    if RESERVED_DEVICE_NAMES.contains(&stem.as_str()) {
        return Err(UploadError::UnsupportedMedia);
    }
    Ok(SafeFilename(raw.to_owned()))
}

/// The verdict on one file part: the name and type it may be stored under and what its first
/// bytes must look like.
#[derive(Debug, Clone)]
pub struct FileCheck {
    pub filename: SafeFilename,
    pub content_type: String,
    rule: &'static ExtRule,
}

impl std::fmt::Debug for ExtRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtRule")
            .field("ext", &self.ext)
            .finish_non_exhaustive()
    }
}

impl FileCheck {
    /// Checks the name and the declared type of a part against what `route` accepts.
    pub fn of(
        route: UploadRoute,
        filename: Option<&str>,
        content_type: Option<&str>,
    ) -> Result<FileCheck, UploadError> {
        let filename = safe_name(filename.ok_or(UploadError::UnsupportedMedia)?)?;
        let lowered = filename.as_str().to_ascii_lowercase();
        let rest: Vec<&str> = lowered.split('.').skip(1).collect();
        let (extension, middle) = rest.split_last().ok_or(UploadError::UnsupportedMedia)?;
        if middle
            .iter()
            .any(|segment| EXECUTABLE_SEGMENTS.contains(segment))
        {
            return Err(UploadError::UnsupportedMedia);
        }
        let rule = RULES
            .iter()
            .find(|rule| rule.ext == *extension && route.kinds().contains(&rule.kind))
            .ok_or(UploadError::UnsupportedMedia)?;
        let essence = declared_essence(content_type)?;
        if essence != GENERIC && !rule.types.contains(&essence.as_str()) {
            return Err(UploadError::UnsupportedMedia);
        }
        Ok(FileCheck {
            filename,
            content_type: if essence == GENERIC {
                rule.types.first().copied().unwrap_or(GENERIC).to_owned()
            } else {
                essence
            },
            rule,
        })
    }

    pub fn extension(&self) -> &'static str {
        self.rule.ext
    }

    pub fn kind(&self) -> FileKind {
        self.rule.kind
    }

    /// Whether the first bytes of the file are what its extension says.
    pub fn sniff(&self, head: &[u8]) -> Result<(), UploadError> {
        let looks_right = match self.rule.sniff {
            Sniff::Text => text_head(head),
            Sniff::Prefix(prefixes) => prefixes.iter().any(|prefix| head.starts_with(prefix)),
            Sniff::FtypAt4 => head.get(4..8) == Some(b"ftyp".as_slice()),
            Sniff::Riff(tag) => {
                head.starts_with(b"RIFF") && head.get(8..12) == Some(tag.as_slice())
            }
        };
        if looks_right {
            Ok(())
        } else {
            Err(UploadError::UnsupportedMedia)
        }
    }

    fn is_text(&self) -> bool {
        matches!(self.rule.sniff, Sniff::Text)
    }
}

fn declared_essence(content_type: Option<&str>) -> Result<String, UploadError> {
    let Some(raw) = content_type else {
        return Ok(GENERIC.to_owned());
    };
    let essence = raw
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let token = |c: char| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '+' | '-');
    if essence.is_empty() || essence.matches('/').count() != 1 || !essence.chars().all(token) {
        return Err(UploadError::UnsupportedMedia);
    }
    Ok(essence)
}

fn text_head(head: &[u8]) -> bool {
    if head.contains(&0) {
        return false;
    }
    match std::str::from_utf8(head) {
        Ok(_) => true,
        Err(error) => error.error_len().is_none(),
    }
}

/// Reads the chunks of a file as they pass, besides the upstreams: the parser of a batch input
/// file, for one.
pub trait Tap: Send {
    fn feed<'a>(&'a mut self, chunk: &'a Bytes) -> BoxFuture<'a, Result<(), AppError>>;

    /// The file has ended; a refusal here still stops every upstream.
    fn end(&mut self) -> BoxFuture<'_, Result<(), AppError>>;
}

/// What the tee needs to judge one file.
pub struct FanoutSpec {
    pub check: FileCheck,
    /// The most bytes the file may have. The tee ends the read at the first byte over it.
    pub max_bytes: u64,
    pub tap: Option<Box<dyn Tap>>,
}

/// How the read of the file ended.
#[derive(Debug)]
pub enum FanoutEnd {
    /// Every byte was read and judged; the count is what really arrived.
    Complete { bytes: u64 },
    /// The file was refused; every upstream saw its body fail.
    Rejected(AppError),
    /// Every upstream stopped reading before the end.
    Abandoned,
}

type Branch = mpsc::Receiver<Result<Bytes, io::Error>>;

struct Pending {
    source: FileBody,
    spec: FanoutSpec,
    senders: Vec<mpsc::Sender<Result<Bytes, io::Error>>>,
    waiting: usize,
}

/// One uploaded file on its way to several upstreams. Each upstream takes its own branch, the
/// first byte is read once every branch has been taken, and the slowest branch sets the pace:
/// nothing is buffered beyond the channels of the branches, nothing is written to disk.
pub struct Fanout {
    pending: Mutex<Option<Pending>>,
    branches: Mutex<BTreeMap<DeploymentId, Branch>>,
    end: Arc<Mutex<Option<FanoutEnd>>>,
}

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Fanout {
    pub fn new(source: FileBody, spec: FanoutSpec) -> Arc<Fanout> {
        Arc::new(Fanout {
            pending: Mutex::new(Some(Pending {
                source,
                spec,
                senders: Vec::new(),
                waiting: 0,
            })),
            branches: Mutex::new(BTreeMap::new()),
            end: Arc::new(Mutex::new(None)),
        })
    }

    /// Makes one branch per deployment. The read starts when the last of them is taken.
    pub fn expect(&self, deployments: &[DeploymentId]) {
        let mut pending = locked(&self.pending);
        let Some(pending) = pending.as_mut() else {
            return;
        };
        let mut branches = locked(&self.branches);
        branches.clear();
        pending.senders.clear();
        for deployment in deployments {
            let (tx, rx) = mpsc::channel(CHANNEL_CHUNKS);
            pending.senders.push(tx);
            branches.insert(*deployment, rx);
        }
        pending.waiting = deployments.len();
    }

    /// The body of the branch of `deployment`, once.
    pub fn take(
        &self,
        deployment: DeploymentId,
    ) -> Option<BoxStream<'static, Result<Bytes, io::Error>>> {
        let rx = locked(&self.branches).remove(&deployment)?;
        let ready = {
            let mut pending = locked(&self.pending);
            let slot = pending.as_mut()?;
            slot.waiting = slot.waiting.saturating_sub(1);
            if slot.waiting == 0 {
                pending.take()
            } else {
                None
            }
        };
        if let Some(pending) = ready {
            tokio::spawn(pump(pending, Arc::clone(&self.end)));
        }
        Some(
            stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            })
            .boxed(),
        )
    }

    /// The bytes the file turned out to have, once every one of them was read and judged.
    pub fn completed_bytes(&self) -> Option<u64> {
        match &*locked(&self.end) {
            Some(FanoutEnd::Complete { bytes }) => Some(*bytes),
            Some(FanoutEnd::Rejected(_) | FanoutEnd::Abandoned) | None => None,
        }
    }

    /// How the read ended, once it has.
    pub fn take_end(&self) -> Option<FanoutEnd> {
        locked(&self.end).take()
    }
}

struct Pump {
    sinks: Vec<mpsc::Sender<Result<Bytes, io::Error>>>,
    check: FileCheck,
    tap: Option<Box<dyn Tap>>,
    max_bytes: u64,
    total: u64,
    head: Vec<u8>,
    held: Vec<Bytes>,
    sniffed: bool,
}

impl Pump {
    /// Judges and forwards one chunk; `false` when no upstream is left to read it.
    async fn accept(&mut self, chunk: Bytes) -> Result<bool, AppError> {
        self.total = self
            .total
            .saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
        if self.total > self.max_bytes {
            return Err(UploadError::TooLarge {
                limit_bytes: self.max_bytes,
            }
            .into());
        }
        if self.check.is_text() && chunk.contains(&0) {
            return Err(UploadError::UnsupportedMedia.into());
        }
        if self.sniffed {
            return self.forward(chunk).await;
        }
        let room = SNIFF_WINDOW.saturating_sub(self.head.len());
        self.head.extend(chunk.iter().take(room));
        self.held.push(chunk);
        if self.head.len() >= SNIFF_WINDOW {
            return self.release().await;
        }
        Ok(true)
    }

    async fn release(&mut self) -> Result<bool, AppError> {
        self.check.sniff(&self.head)?;
        self.sniffed = true;
        let mut alive = true;
        for chunk in std::mem::take(&mut self.held) {
            alive = self.forward(chunk).await?;
        }
        Ok(alive)
    }

    async fn forward(&mut self, chunk: Bytes) -> Result<bool, AppError> {
        if let Some(tap) = self.tap.as_mut() {
            tap.feed(&chunk).await?;
        }
        let sent = join_all(self.sinks.iter().map(|sink| sink.send(Ok(chunk.clone())))).await;
        let mut kept = sent.iter().map(Result::is_ok);
        self.sinks.retain(|_| kept.next().unwrap_or(false));
        Ok(!self.sinks.is_empty())
    }

    async fn finish(&mut self) -> Result<(), AppError> {
        if !self.sniffed {
            self.release().await?;
        }
        if self.total == 0 {
            return Err(AppError::InvalidRequest {
                reason: "the file is empty".to_owned(),
            });
        }
        match self.tap.as_mut() {
            Some(tap) => tap.end().await,
            None => Ok(()),
        }
    }
}

async fn pump(pending: Pending, end: Arc<Mutex<Option<FanoutEnd>>>) {
    let Pending {
        mut source,
        spec,
        senders,
        ..
    } = pending;
    let mut state = Pump {
        sinks: senders,
        check: spec.check,
        tap: spec.tap,
        max_bytes: spec.max_bytes,
        total: 0,
        head: Vec::new(),
        held: Vec::new(),
        sniffed: false,
    };
    let outcome = read_all(&mut source, &mut state).await;
    match outcome {
        Ok(true) => {
            *locked(&end) = Some(FanoutEnd::Complete { bytes: state.total });
        }
        Ok(false) => {
            *locked(&end) = Some(FanoutEnd::Abandoned);
        }
        Err(error) => {
            tracing::warn!(event = "upload_rejected", error = %error);
            *locked(&end) = Some(FanoutEnd::Rejected(error));
            for sink in &state.sinks {
                if sink
                    .send(Err(io::Error::other("the upload was rejected")))
                    .await
                    .is_err()
                {
                    tracing::debug!(event = "upload_branch_gone");
                }
            }
        }
    }
}

async fn read_all(source: &mut FileBody, state: &mut Pump) -> Result<bool, AppError> {
    while let Some(item) = source.next().await {
        if !state.accept(item?).await? {
            return Ok(false);
        }
    }
    state.finish().await?;
    Ok(true)
}
