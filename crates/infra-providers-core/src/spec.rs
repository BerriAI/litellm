//! The provider spec schema (§7.4.2), its validated form and its canonical hash (§7.4.3).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::error::ErrorRule;
use globset::GlobMatcher;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::UsageSource;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_ports::provider::{
    Capabilities, DeploymentView, JobTerminal, ModelFlags, ParamMatrix, Protocol, ProtocolSet,
    UnsupportedFlags,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;

pub const SCHEMA_VERSION: u32 = 1;
/// The Messages output cap: a required field, always sent.
pub const MESSAGES_CAP: &str = "max_tokens";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderSpec {
    pub schema_version: u32,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default)]
    pub aliases: BTreeSet<String>,
    pub family: Family,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quirks: Option<String>,
    pub trust: Trust,
    pub endpoint: EndpointSpec,
    pub auth: AuthSpec,
    #[serde(default)]
    pub protocols: ProtocolsSpec,
    #[serde(default)]
    pub params: ParamsSpec,
    pub usage: UsageSpec,
    #[serde(default)]
    pub errors: ErrorsSpec,
    #[serde(default)]
    pub settlement: SettlementSpec,
    pub cost_bound: CostBoundSpec,
    #[serde(default)]
    pub streaming: StreamingSpec,
    #[serde(default)]
    pub capabilities: CapabilitiesSpec,
    #[serde(default)]
    pub model_listing: ModelListingSpec,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub services: BTreeMap<SpecService, ServiceSpec>,
}

impl ProviderSpec {
    /// Parses one spec; an unknown field anywhere is rejected (§7.4.3 rule 1). The error keeps
    /// only the parser's message, never a snippet of the input.
    pub fn from_toml(text: &str) -> Result<ProviderSpec, SpecError> {
        toml::from_str(text).map_err(|e| SpecError::Parse(e.message().to_owned()))
    }

    /// Every field in schema order with defaults spelled out and maps sorted, so formatting,
    /// key order, comments and omitted defaults do not change the hash.
    pub fn canonical_toml(&self) -> Result<String, SpecError> {
        toml::to_string(self).map_err(|e| SpecError::Canonical(e.to_string()))
    }
}

/// `sha256` of the canonical TOML (§7.4.3), pinned with the catalog version (D28).
pub fn spec_hash(canonical_toml: &str) -> [u8; 32] {
    Sha256::digest(canonical_toml.as_bytes()).into()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    CompatConfig,
    CompatQuirks,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trust {
    Builtin,
    Unverified,
    Attested,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseUrlOverride {
    Deployment,
    Required,
    #[default]
    Never,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default)]
    pub base_url_override: BaseUrlOverride,
    #[serde(default)]
    pub allow_private_network: bool,
    #[serde(default)]
    pub query: BTreeMap<String, String>,
    #[serde(default)]
    pub paths: EndpointPaths,
}

/// Paths relative to `base_url`; an undeclared protocol uses the OpenAI default path.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointPaths {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub responses: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_completion: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_transcriptions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_speech: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_generations: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_edits: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_variations: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moderations: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub videos: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batches: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decisions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extraction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count_tokens: Option<String>,
}

impl EndpointPaths {
    /// The path of `protocol`, else its OpenAI default.
    pub fn path(&self, protocol: SpecProtocol) -> &str {
        let (declared, default) = match protocol {
            SpecProtocol::Chat => (&self.chat, "/chat/completions"),
            SpecProtocol::Responses => (&self.responses, "/responses"),
            SpecProtocol::Messages => (&self.messages, "/messages"),
            SpecProtocol::Embeddings => (&self.embeddings, "/embeddings"),
            SpecProtocol::TextCompletion => (&self.text_completion, "/completions"),
        };
        declared.as_deref().unwrap_or(default)
    }

    pub fn declared(&self) -> impl Iterator<Item = (&'static str, &str)> {
        [
            ("chat", &self.chat),
            ("responses", &self.responses),
            ("messages", &self.messages),
            ("embeddings", &self.embeddings),
            ("text_completion", &self.text_completion),
            ("audio_transcriptions", &self.audio_transcriptions),
            ("audio_speech", &self.audio_speech),
            ("image_generations", &self.image_generations),
            ("image_edits", &self.image_edits),
            ("image_variations", &self.image_variations),
            ("moderations", &self.moderations),
            ("ocr", &self.ocr),
            ("rerank", &self.rerank),
            ("files", &self.files),
            ("videos", &self.videos),
            ("batches", &self.batches),
            ("search", &self.search),
            ("decisions", &self.decisions),
            ("extraction", &self.extraction),
            ("models", &self.models),
            ("count_tokens", &self.count_tokens),
        ]
        .into_iter()
        .filter_map(|(name, path)| path.as_deref().map(|path| (name, path)))
    }
}

/// A call shape beyond the generative protocols that a spec can declare in `[services.*]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecService {
    ImagesGenerate,
    ImagesEdit,
    ImagesVariation,
    AudioTranscription,
    AudioSpeech,
    Rerank,
    Moderations,
    Ocr,
    Files,
    VideoCreate,
    Batches,
    Search,
    Decisions,
    Extraction,
}

impl SpecService {
    pub const ALL: [SpecService; 14] = [
        SpecService::ImagesGenerate,
        SpecService::ImagesEdit,
        SpecService::ImagesVariation,
        SpecService::AudioTranscription,
        SpecService::AudioSpeech,
        SpecService::Rerank,
        SpecService::Moderations,
        SpecService::Ocr,
        SpecService::Files,
        SpecService::VideoCreate,
        SpecService::Batches,
        SpecService::Search,
        SpecService::Decisions,
        SpecService::Extraction,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SpecService::ImagesGenerate => "images_generate",
            SpecService::ImagesEdit => "images_edit",
            SpecService::ImagesVariation => "images_variation",
            SpecService::AudioTranscription => "audio_transcription",
            SpecService::AudioSpeech => "audio_speech",
            SpecService::Rerank => "rerank",
            SpecService::Moderations => "moderations",
            SpecService::Ocr => "ocr",
            SpecService::Files => "files",
            SpecService::VideoCreate => "video_create",
            SpecService::Batches => "batches",
            SpecService::Search => "search",
            SpecService::Decisions => "decisions",
            SpecService::Extraction => "extraction",
        }
    }

    pub fn family(self) -> EndpointFamily {
        match self {
            SpecService::ImagesGenerate
            | SpecService::ImagesEdit
            | SpecService::ImagesVariation => EndpointFamily::Images,
            SpecService::AudioTranscription | SpecService::AudioSpeech => EndpointFamily::Audio,
            SpecService::Rerank => EndpointFamily::Rerank,
            SpecService::Moderations => EndpointFamily::Moderations,
            SpecService::Ocr => EndpointFamily::Ocr,
            SpecService::Files => EndpointFamily::Files,
            SpecService::VideoCreate => EndpointFamily::Video,
            SpecService::Batches => EndpointFamily::Batches,
            SpecService::Search => EndpointFamily::Search,
            SpecService::Decisions => EndpointFamily::Decisions,
            SpecService::Extraction => EndpointFamily::Extraction,
        }
    }

    pub fn protocol(self) -> Option<Protocol> {
        Some(match self {
            SpecService::ImagesGenerate => Protocol::ImageGeneration,
            SpecService::ImagesEdit => Protocol::ImageEdit,
            SpecService::ImagesVariation => Protocol::ImageVariation,
            SpecService::AudioTranscription => Protocol::Transcription,
            SpecService::AudioSpeech => Protocol::Speech,
            SpecService::Rerank => Protocol::Rerank,
            SpecService::Moderations => Protocol::Moderations,
            SpecService::Ocr => Protocol::Ocr,
            SpecService::Decisions => Protocol::Decisions,
            SpecService::Extraction => Protocol::Extraction,
            SpecService::Files
            | SpecService::VideoCreate
            | SpecService::Batches
            | SpecService::Search => return None,
        })
    }

    pub fn of(protocol: Protocol) -> Option<SpecService> {
        SpecService::ALL
            .into_iter()
            .find(|service| service.protocol() == Some(protocol))
    }

    /// The metering sources a spec may name for this service; each is a quantity the service's
    /// response (or request) reports and the usage schema can carry.
    pub fn units(self) -> &'static [ServiceUnits] {
        match self {
            SpecService::ImagesGenerate
            | SpecService::ImagesEdit
            | SpecService::ImagesVariation => &[ServiceUnits::Count, ServiceUnits::Pixels],
            SpecService::AudioTranscription => &[ServiceUnits::Seconds, ServiceUnits::Tokens],
            SpecService::AudioSpeech => &[
                ServiceUnits::Characters,
                ServiceUnits::Seconds,
                ServiceUnits::Tokens,
            ],
            SpecService::Rerank => &[
                ServiceUnits::SearchUnits,
                ServiceUnits::Queries,
                ServiceUnits::Tokens,
            ],
            SpecService::Moderations | SpecService::Decisions | SpecService::Extraction => {
                &[ServiceUnits::Tokens]
            }
            SpecService::Ocr => &[ServiceUnits::Pages, ServiceUnits::Credits],
            SpecService::Files | SpecService::Batches => &[ServiceUnits::Count],
            SpecService::VideoCreate => &[ServiceUnits::Seconds],
            SpecService::Search => &[ServiceUnits::Queries],
        }
    }

    /// Whether the upstream can answer with a stream.
    pub fn streamable(self) -> bool {
        matches!(
            self,
            SpecService::ImagesGenerate
                | SpecService::ImagesEdit
                | SpecService::AudioTranscription
                | SpecService::AudioSpeech
        )
    }

    /// The path of the service among `paths`, when the spec declares one.
    pub fn path(self, paths: &EndpointPaths) -> Option<&str> {
        let declared = match self {
            SpecService::ImagesGenerate => &paths.image_generations,
            SpecService::ImagesEdit => &paths.image_edits,
            SpecService::ImagesVariation => &paths.image_variations,
            SpecService::AudioTranscription => &paths.audio_transcriptions,
            SpecService::AudioSpeech => &paths.audio_speech,
            SpecService::Rerank => &paths.rerank,
            SpecService::Moderations => &paths.moderations,
            SpecService::Ocr => &paths.ocr,
            SpecService::Files => &paths.files,
            SpecService::VideoCreate => &paths.videos,
            SpecService::Batches => &paths.batches,
            SpecService::Search => &paths.search,
            SpecService::Decisions => &paths.decisions,
            SpecService::Extraction => &paths.extraction,
        };
        declared.as_deref()
    }
}

impl fmt::Display for SpecService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The quantity a service is metered in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceUnits {
    Count,
    Pixels,
    Seconds,
    Characters,
    Tokens,
    Queries,
    SearchUnits,
    Pages,
    Credits,
}

/// One declared service (§7.4.2 `[services.<name>]`). `native` names a compiled-in
/// implementation for an upstream whose wire format is not OpenAI shaped; without it the shared
/// OpenAI-shaped implementation serves the call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServiceSpec {
    #[serde(default)]
    pub stream: bool,
    pub units: ServiceUnits,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub status_map: BTreeMap<String, JobEnd>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_path: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub models: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<ImageSpec>,
}

/// What a decisions service takes of the images of a request; a service without it takes none.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_images: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_image_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub media_types: BTreeSet<String>,
    /// The deployment parameter that must be `"true"` for the service to take images at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_param: Option<String>,
    /// Whether the images are sent as assets, which the service then takes by reference.
    #[serde(default)]
    pub assets: bool,
}

/// How a status literal of an upstream job ends it; a literal the map does not name keeps the job
/// running.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobEnd {
    Completed,
    Failed,
    Expired,
    Cancelled,
}

impl JobEnd {
    pub fn terminal(self) -> JobTerminal {
        match self {
            JobEnd::Completed => JobTerminal::Completed,
            JobEnd::Failed => JobTerminal::Failed,
            JobEnd::Expired => JobTerminal::Expired,
            JobEnd::Cancelled => JobTerminal::Cancelled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthKind {
    Header,
    Query,
    None,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthSpec {
    pub kind: AuthKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<String>,
    /// `{key}` is the only placeholder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default)]
    pub optional: bool,
    /// The key is the calling user's own personal connection token, never a credential of the
    /// deployment (design §7.3.5, user ruling 28 of 2026-12-04). Built-in header specs only.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub personal_connection: bool,
    #[serde(default)]
    pub static_headers: BTreeMap<String, String>,
    /// A protocol whose endpoint takes the key under another header (deepseek `/anthropic`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<ProtocolAuth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub responses: Option<ProtocolAuth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<ProtocolAuth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<ProtocolAuth>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_completion: Option<ProtocolAuth>,
}

/// The header auth of one protocol; its static headers are sent besides the spec-wide ones.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolAuth {
    pub header: String,
    /// `{key}` is the only placeholder; absent sends the key as it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default)]
    pub static_headers: BTreeMap<String, String>,
}

/// The auth a request of one protocol is sent with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectiveAuth<'a> {
    pub kind: AuthKind,
    pub header: Option<&'a str>,
    pub format: &'a str,
    pub optional: bool,
    pub static_headers: [Option<&'a BTreeMap<String, String>>; 2],
}

impl AuthSpec {
    pub fn protocol(&self, protocol: SpecProtocol) -> Option<&ProtocolAuth> {
        match protocol {
            SpecProtocol::Chat => self.chat.as_ref(),
            SpecProtocol::Responses => self.responses.as_ref(),
            SpecProtocol::Messages => self.messages.as_ref(),
            SpecProtocol::Embeddings => self.embeddings.as_ref(),
            SpecProtocol::TextCompletion => self.text_completion.as_ref(),
        }
    }

    /// The auth of `protocol` (`None`: a request of no protocol, such as the model list).
    pub fn effective(&self, protocol: Option<SpecProtocol>) -> EffectiveAuth<'_> {
        match protocol.and_then(|p| self.protocol(p)) {
            Some(own) => EffectiveAuth {
                kind: self.kind,
                header: Some(own.header.as_str()),
                format: own.format.as_deref().unwrap_or(KEY_PLACEHOLDER),
                optional: self.optional,
                static_headers: [Some(&self.static_headers), Some(&own.static_headers)],
            },
            None => EffectiveAuth {
                kind: self.kind,
                header: self.header.as_deref(),
                format: self.format.as_deref().unwrap_or(KEY_PLACEHOLDER),
                optional: self.optional,
                static_headers: [Some(&self.static_headers), None],
            },
        }
    }
}

pub const KEY_PLACEHOLDER: &str = "{key}";

/// A protocol a spec can declare in `[protocols.*]` and `[params.*]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecProtocol {
    Chat,
    Responses,
    Messages,
    Embeddings,
    TextCompletion,
}

impl SpecProtocol {
    pub const ALL: [SpecProtocol; 5] = [
        SpecProtocol::Chat,
        SpecProtocol::Responses,
        SpecProtocol::Messages,
        SpecProtocol::Embeddings,
        SpecProtocol::TextCompletion,
    ];

    pub fn protocol(self) -> Protocol {
        match self {
            SpecProtocol::Chat => Protocol::Chat,
            SpecProtocol::Responses => Protocol::Responses,
            SpecProtocol::Messages => Protocol::Messages,
            SpecProtocol::Embeddings => Protocol::Embeddings,
            SpecProtocol::TextCompletion => Protocol::TextCompletion,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SpecProtocol::Chat => "chat",
            SpecProtocol::Responses => "responses",
            SpecProtocol::Messages => "messages",
            SpecProtocol::Embeddings => "embeddings",
            SpecProtocol::TextCompletion => "text_completion",
        }
    }

    pub(crate) fn of(protocol: Protocol) -> Option<SpecProtocol> {
        SpecProtocol::ALL
            .into_iter()
            .find(|p| p.protocol() == protocol)
    }
}

impl fmt::Display for SpecProtocol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamUsage {
    /// The gateway injects `stream_options.include_usage` (§8.4).
    StreamOptions,
    Always,
    /// The upstream reports no streamed usage: `ContractEstimated`.
    #[default]
    None,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerativeProtocol {
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_usage: StreamUsage,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoreMode {
    /// The gateway always calls with `store = false` (§8.15).
    #[default]
    ForceFalse,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesProtocol {
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub store: StoreMode,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingsProtocol {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_batch: Option<u32>,
    #[serde(default)]
    pub encoding_formats: BTreeSet<String>,
    #[serde(default)]
    pub dimensions: bool,
}

/// Model-level endpoints (`providers.json` `model_supported_endpoints`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EndpointRule {
    #[serde(rename = "match")]
    pub pattern: String,
    pub endpoints: BTreeSet<SpecProtocol>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtocolsSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<GenerativeProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub responses: Option<ResponsesProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<GenerativeProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<EmbeddingsProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_completion: Option<GenerativeProtocol>,
    #[serde(default)]
    pub model_rules: Vec<EndpointRule>,
}

impl ProtocolsSpec {
    pub fn declared(&self) -> impl Iterator<Item = SpecProtocol> {
        [
            (SpecProtocol::Chat, self.chat.is_some()),
            (SpecProtocol::Responses, self.responses.is_some()),
            (SpecProtocol::Messages, self.messages.is_some()),
            (SpecProtocol::Embeddings, self.embeddings.is_some()),
            (SpecProtocol::TextCompletion, self.text_completion.is_some()),
        ]
        .into_iter()
        .filter_map(|(protocol, declared)| declared.then_some(protocol))
    }

    /// The streamed-usage mode of a protocol that has one.
    pub fn stream_usage(&self, protocol: SpecProtocol) -> Option<StreamUsage> {
        match protocol {
            SpecProtocol::Chat => self.chat.as_ref(),
            SpecProtocol::Messages => self.messages.as_ref(),
            SpecProtocol::TextCompletion => self.text_completion.as_ref(),
            SpecProtocol::Responses | SpecProtocol::Embeddings => None,
        }
        .map(|p| p.stream_usage)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClampWhen {
    #[serde(rename = "n > 1")]
    NAboveOne,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clamp {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<ClampWhen>,
}

/// How a chat request's message content is shaped on the way out. Without a mode the content is
/// forwarded as sent, less any `cache_control` marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentMode {
    /// A content list of text parts becomes one string, a part of any other type is refused.
    FlattenText,
    /// `cache_control` markers are forwarded instead of removed.
    PreserveCacheControl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtraKind {
    String,
    Integer,
    Number,
    Boolean,
    Object,
    Array,
}

/// A parameter the upstream documents that the request types do not name: forwarded as sent when
/// its value has the declared type and lies within the declared range, refused otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraParam {
    #[serde(rename = "type")]
    pub kind: ExtraKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

impl ExtraParam {
    pub fn admits(&self, value: &serde_json::Value) -> bool {
        let typed = match self.kind {
            ExtraKind::String => value.is_string(),
            ExtraKind::Integer => value.is_i64() || value.is_u64(),
            ExtraKind::Number => value.is_number(),
            ExtraKind::Boolean => value.is_boolean(),
            ExtraKind::Object => value.is_object(),
            ExtraKind::Array => value.is_array(),
        };
        let Some(number) = value.as_f64().filter(|_| typed) else {
            return typed && self.min.is_none() && self.max.is_none();
        };
        self.min.is_none_or(|min| number >= min) && self.max.is_none_or(|max| number <= max)
    }

    pub fn numeric(&self) -> bool {
        matches!(self.kind, ExtraKind::Integer | ExtraKind::Number)
    }
}

/// Narrows or widens a protocol's support table for matching models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamRule {
    #[serde(rename = "match")]
    pub pattern: String,
    #[serde(default)]
    pub remove: BTreeSet<String>,
    #[serde(default)]
    pub add: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamTable {
    /// The request field that carries the output cap (§7.4.5); required for chat, responses
    /// and text_completion when the cap is enforced. Messages always use `max_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_cap: Option<String>,
    #[serde(default)]
    pub supported: BTreeSet<String>,
    /// Client name -> upstream name, applied when the request is serialized.
    #[serde(default)]
    pub renames: BTreeMap<String, String>,
    #[serde(default)]
    pub clamps: BTreeMap<String, Clamp>,
    /// Forced values that override the client's.
    #[serde(default)]
    pub fixed: BTreeMap<String, toml::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<ContentMode>,
    /// Parameters beyond the request type that the upstream documents (not listed in `supported`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, ExtraParam>,
    /// Keys nested below a field of the request type that the upstream documents but the type
    /// does not name, as dotted paths without indices (`tools.search_context_size`). The gateway
    /// refuses every other nested key a client sends (user ruling 122).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub nested: BTreeSet<String>,
    /// The values a parameter may take, as the JSON the client sends: `name` for the whole value,
    /// `name.member` for a member of an object value. Any other value is refused.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub allowed_values: BTreeMap<String, Vec<toml::Value>>,
    #[serde(default)]
    pub model_rules: Vec<ParamRule>,
    /// Parameter -> the catalog capability it needs. The parameter is sent when the catalog says
    /// the model has the capability or does not say; when the catalog states the model lacks it,
    /// the parameter is unsupported and the deployment's `unsupported_params` policy applies
    /// (user ruling 2026-12-04).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub requires_capability: BTreeMap<String, CapabilityFlag>,
}

/// A catalog capability a parameter can require.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityFlag {
    Reasoning,
    ThinkingAlwaysOn,
    AdaptiveThinking,
    FunctionCalling,
    ResponseSchema,
}

impl CapabilityFlag {
    /// The catalog states the model lacks this capability (`supports_x: false`); a capability
    /// the catalog leaves out, or a model it does not list, is not stated unsupported.
    pub fn stated_unsupported(self, flags: ModelFlags) -> bool {
        let lacks = flags.unsupported;
        match self {
            CapabilityFlag::Reasoning => lacks.reasoning,
            CapabilityFlag::ThinkingAlwaysOn => lacks.thinking_always_on,
            CapabilityFlag::AdaptiveThinking => lacks.adaptive_thinking,
            CapabilityFlag::FunctionCalling => lacks.function_calling,
            CapabilityFlag::ResponseSchema => lacks.response_schema,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamsSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<ParamTable>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub responses: Option<ParamTable>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<ParamTable>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embeddings: Option<ParamTable>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_completion: Option<ParamTable>,
}

impl ParamsSpec {
    pub fn table(&self, protocol: SpecProtocol) -> Option<&ParamTable> {
        match protocol {
            SpecProtocol::Chat => self.chat.as_ref(),
            SpecProtocol::Responses => self.responses.as_ref(),
            SpecProtocol::Messages => self.messages.as_ref(),
            SpecProtocol::Embeddings => self.embeddings.as_ref(),
            SpecProtocol::TextCompletion => self.text_completion.as_ref(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageSourceSpec {
    Upstream,
    Estimated,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnreadableUsageSpec {
    #[default]
    Malformed,
    Estimated,
}

impl UnreadableUsageSpec {
    fn is_default(&self) -> bool {
        *self == UnreadableUsageSpec::default()
    }
}

/// `prompt_tokens` (the OpenAI field), or `total_tokens` for an upstream whose embeddings answer
/// reports only the total, which for embeddings is the input alone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingsInputSpec {
    #[default]
    PromptTokens,
    TotalTokens,
}

impl EmbeddingsInputSpec {
    fn is_default(&self) -> bool {
        *self == EmbeddingsInputSpec::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageSpec {
    pub source: UsageSourceSpec,
    /// A `domain::usage::normalize::UsageMapping` id.
    pub mapping: String,
    /// What a usage object that cannot be deserialized or normalized settles as: `malformed`
    /// fails the call, `estimated` bills the admission bound.
    #[serde(default, skip_serializing_if = "UnreadableUsageSpec::is_default")]
    pub unreadable: UnreadableUsageSpec,
    /// The usage field an embeddings answer counts its input tokens in.
    #[serde(default, skip_serializing_if = "EmbeddingsInputSpec::is_default")]
    pub embeddings_input: EmbeddingsInputSpec,
    #[serde(default)]
    pub extras: Vec<String>,
    #[serde(default)]
    pub server_tool_counts: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorRuleSpec {
    pub status: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_contains: Option<String>,
    /// An `UpstreamErrorClass` variant name, e.g. `ContextWindow`.
    pub class: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorsSpec {
    #[serde(default)]
    pub retry_after_headers: Vec<String>,
    #[serde(default)]
    pub rules: Vec<ErrorRuleSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub url: String,
    pub checked_on: String,
    pub quote: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettlementSpec {
    /// Statuses that settle at 0 when received before the commit point (§8.7.1 `ProvenZero`).
    #[serde(default)]
    pub proven_zero: BTreeSet<u16>,
    #[serde(default)]
    pub proven_zero_5xx: BTreeSet<u16>,
    #[serde(default)]
    pub contract_evidence: Vec<Evidence>,
}

/// `tokenizer:<name> | count_tokens | context_window`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum InputSource {
    Tokenizer(String),
    CountTokens,
    ContextWindow,
}

const TOKENIZER_PREFIX: &str = "tokenizer:";
const PER_IMAGE_PREFIX: &str = "per_image_tokens:";

impl TryFrom<String> for InputSource {
    type Error = String;

    fn try_from(text: String) -> Result<InputSource, String> {
        match text.as_str() {
            "count_tokens" => Ok(InputSource::CountTokens),
            "context_window" => Ok(InputSource::ContextWindow),
            other => other
                .strip_prefix(TOKENIZER_PREFIX)
                .filter(|name| !name.is_empty())
                .map(|name| InputSource::Tokenizer(name.to_owned()))
                .ok_or_else(|| format!("unknown cost_bound.input `{other}`")),
        }
    }
}

impl From<InputSource> for String {
    fn from(source: InputSource) -> String {
        match source {
            InputSource::Tokenizer(name) => format!("{TOKENIZER_PREFIX}{name}"),
            InputSource::CountTokens => "count_tokens".to_owned(),
            InputSource::ContextWindow => "context_window".to_owned(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogCap {
    /// The catalog's `max_output_tokens`.
    Catalog,
}

/// The output cap injected when the client gives none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DefaultOutputCap {
    Tokens(u64),
    Named(CatalogCap),
}

/// `unbounded | per_image_tokens:<n>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ImageInput {
    Unbounded,
    PerImageTokens(u64),
}

impl TryFrom<String> for ImageInput {
    type Error = String;

    fn try_from(text: String) -> Result<ImageInput, String> {
        if text == "unbounded" {
            return Ok(ImageInput::Unbounded);
        }
        text.strip_prefix(PER_IMAGE_PREFIX)
            .and_then(|n| n.parse().ok())
            .map(ImageInput::PerImageTokens)
            .ok_or_else(|| format!("unknown cost_bound.image_input `{text}`"))
    }
}

impl From<ImageInput> for String {
    fn from(input: ImageInput) -> String {
        match input {
            ImageInput::Unbounded => "unbounded".to_owned(),
            ImageInput::PerImageTokens(n) => format!("{PER_IMAGE_PREFIX}{n}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSchemaOverhead {
    /// The counted input already includes the tool schemas.
    Tokenizer,
    /// A request with tool schemas is bounded by the context window.
    ContextWindow,
}

/// Server-side tools the upstream bills by itself (web search, code execution, connectors).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServerTools {
    /// The upstream has no separately billed server tools.
    None,
    /// Any declared server tool makes the request unboundable.
    #[default]
    Unbounded,
}

/// File and PDF input, which no tokenizer counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileInput {
    /// Any file or document part makes the request unboundable.
    #[default]
    Unbounded,
    /// A request with files is bounded by the context window.
    ContextWindow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CostBoundSpec {
    pub input: InputSource,
    pub output_cap_enforced: bool,
    pub default_output_cap: DefaultOutputCap,
    pub image_input: ImageInput,
    pub tool_schema_overhead: ToolSchemaOverhead,
    /// Reasoning tokens count toward the output cap; when false a reasoning model or a request
    /// that turns reasoning on is unboundable (E-T10-1 ③).
    #[serde(default)]
    pub reasoning_in_cap: bool,
    #[serde(default)]
    pub server_tools: ServerTools,
    #[serde(default)]
    pub file_input: FileInput,
    /// Declared protocols whose upstream does not enforce the cap although the others do; their
    /// requests are unboundable like `output_cap_enforced = false` (matrix: deepseek messages).
    #[serde(default)]
    pub output_cap_unenforced: BTreeSet<SpecProtocol>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamFormat {
    #[default]
    SseOpenai,
    Ndjson,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorEvent {
    #[default]
    DataErrorObject,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommentLines {
    #[default]
    Ignore,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamingSpec {
    #[serde(default)]
    pub format: StreamFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_marker: Option<String>,
    #[serde(default)]
    pub error_event: ErrorEvent,
    #[serde(default)]
    pub comment_lines: CommentLines,
}

/// Provider-level defaults; the catalog wins where it has a value (§8.8).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilitiesSpec {
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub tools: bool,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default)]
    pub prompt_caching: bool,
    /// The endpoint takes the answer written so far as an assistant prefill (chat `prefix: true`,
    /// a trailing assistant turn on messages).
    #[serde(default)]
    pub assistant_prefill: bool,
    /// What a model the price catalog does not list is taken to be able to do: the vendor's
    /// latest behavior, written by the spec's author. Required when a hook reads the catalog
    /// flags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unknown_model: Option<UnknownModelProfile>,
}

/// The flags of a model the catalog has no entry for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnknownModelProfile {
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default)]
    pub thinking_always_on: bool,
    #[serde(default)]
    pub adaptive_thinking: bool,
    #[serde(default)]
    pub function_calling: bool,
    #[serde(default)]
    pub response_schema: bool,
}

impl UnknownModelProfile {
    /// The profile as flags; a model the catalog does not list states nothing unsupported.
    pub fn flags(self) -> ModelFlags {
        ModelFlags {
            reasoning: self.reasoning,
            thinking_always_on: self.thinking_always_on,
            adaptive_thinking: self.adaptive_thinking,
            function_calling: self.function_calling,
            response_schema: self.response_schema,
            unsupported: UnsupportedFlags::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelListingKind {
    OpenaiModels,
    #[default]
    None,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelListingSpec {
    #[serde(default)]
    pub kind: ModelListingKind,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub remote_model_info: bool,
}

/// Every id and alias of the built-in and already loaded specs; a new spec may not reuse one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KnownIds(BTreeSet<String>);

impl KnownIds {
    pub fn new(names: impl IntoIterator<Item = String>) -> KnownIds {
        KnownIds(names.into_iter().collect())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.0.contains(name)
    }

    pub fn with(&self, names: impl IntoIterator<Item = String>) -> KnownIds {
        KnownIds(self.0.iter().cloned().chain(names).collect())
    }
}

/// Two model rules of one section that can match the same model; the later one wins (rule 10).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleOverlap {
    pub section: String,
    pub earlier: String,
    pub later: String,
}

/// The deployment names another base URL while the spec pins its own (§7.4.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the spec does not let a deployment override its base_url")]
pub struct OverrideRefused;

/// The deployment names no base URL and the spec has none of its own (§7.4.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the deployment must supply a base_url")]
pub struct BaseUrlMissing;

/// A spec that passed every §7.4.3 rule; only `validate` builds one.
#[derive(Debug, Clone)]
pub struct ValidatedSpec {
    pub(crate) spec: ProviderSpec,
    pub(crate) hash: [u8; 32],
    pub(crate) base_url: Option<Url>,
    pub(crate) overlaps: Vec<RuleOverlap>,
    pub(crate) endpoint_rules: Vec<(GlobMatcher, ProtocolSet)>,
    /// Aligned with each table's `model_rules`.
    pub(crate) param_rules: BTreeMap<SpecProtocol, Vec<GlobMatcher>>,
    pub(crate) error_rules: Vec<ErrorRule>,
    pub(crate) tokenizer: Option<&'static str>,
}

impl ValidatedSpec {
    pub fn spec(&self) -> &ProviderSpec {
        &self.spec
    }

    /// The spec as served without an attestation of its hash: unverified, so its output cap is
    /// unproven and it cannot declare a 5xx that proves no usage. The hash stays that of the
    /// text it was loaded from.
    pub fn unattested(mut self) -> ValidatedSpec {
        self.spec.trust = Trust::Unverified;
        self.spec.cost_bound.output_cap_enforced = false;
        self.spec.settlement.proven_zero_5xx.clear();
        self
    }

    pub fn hash(&self) -> [u8; 32] {
        self.hash
    }

    pub fn overlaps(&self) -> &[RuleOverlap] {
        &self.overlaps
    }

    pub fn error_rules(&self) -> &[ErrorRule] {
        &self.error_rules
    }

    /// The upstream does not enforce the output cap: a hard-budget scope rejects its calls.
    pub fn unboundable(&self) -> bool {
        !self.spec.cost_bound.output_cap_enforced
    }

    pub fn declared(&self) -> ProtocolSet {
        self.spec
            .protocols
            .declared()
            .map(SpecProtocol::protocol)
            .collect()
    }

    /// The protocols of the declared services; a model rule does not narrow them.
    pub fn services(&self) -> ProtocolSet {
        self.spec
            .services
            .keys()
            .filter_map(|service| service.protocol())
            .collect()
    }

    /// The endpoints of the last model rule matching `model`, else every declared protocol, and
    /// the declared services besides.
    pub fn endpoints_for(&self, model: &str) -> ProtocolSet {
        let generative = self
            .endpoint_rules
            .iter()
            .rev()
            .find(|(glob, _)| glob.is_match(model))
            .map_or_else(|| self.declared(), |(_, endpoints)| *endpoints);
        generative.iter().chain(self.services().iter()).collect()
    }

    /// The client-facing parameters `model` accepts on `protocol`: the support table plus the
    /// rename sources and the fixed parameters (the spec overrides their values), then every
    /// matching model rule in order, less the parameters whose required capability the catalog
    /// states the model lacks, less the deployment's `params_remove` (a deployment can only
    /// narrow, §7.4.7).
    pub fn param_matrix(
        &self,
        protocol: SpecProtocol,
        model: &str,
        d: &DeploymentParams,
        flags: ModelFlags,
    ) -> ParamMatrix {
        let Some(table) = self.spec.params.table(protocol) else {
            return ParamMatrix::default();
        };
        let base: BTreeSet<String> = table
            .supported
            .iter()
            .chain(table.renames.keys())
            .chain(table.fixed.keys())
            .chain(table.extra.keys())
            .cloned()
            .collect();
        let globs = self
            .param_rules
            .get(&protocol)
            .map_or(&[][..], Vec::as_slice);
        let ruled = table
            .model_rules
            .iter()
            .zip(globs)
            .filter(|(_, glob)| glob.is_match(model))
            .fold(base, |set, (rule, _)| {
                set.difference(&rule.remove)
                    .chain(rule.add.iter())
                    .cloned()
                    .collect()
            });
        ParamMatrix {
            supported: ruled
                .into_iter()
                .filter(|name| {
                    table
                        .requires_capability
                        .get(name)
                        .is_none_or(|capability| !capability.stated_unsupported(flags))
                })
                .filter(|name| !d.params_remove.contains(name))
                .collect(),
        }
    }

    /// The flags a call is made with: the catalog's when it lists the model, else the spec's
    /// unknown-model profile (all false when the spec has none, which the validator only allows
    /// for a spec that reads no flags).
    pub fn flags_of(&self, catalog: Option<ModelFlags>) -> ModelFlags {
        catalog.unwrap_or_else(|| {
            self.spec
                .capabilities
                .unknown_model
                .map(UnknownModelProfile::flags)
                .unwrap_or_default()
        })
    }

    /// The request field that carries the output cap of `protocol` (D7 writes the frozen cap
    /// there); `None` for a protocol without output.
    pub fn output_cap_param(&self, protocol: SpecProtocol) -> Option<&str> {
        match protocol {
            SpecProtocol::Messages => Some(MESSAGES_CAP),
            SpecProtocol::Embeddings => None,
            other => self
                .spec
                .params
                .table(other)
                .and_then(|t| t.output_cap.as_deref()),
        }
    }

    /// The client names that set the output cap of `protocol`: the cap field and every rename
    /// source onto it, sources first (`apply` drops the target when both are sent).
    pub fn cap_aliases(&self, protocol: SpecProtocol) -> Vec<&str> {
        let Some(cap) = self.output_cap_param(protocol) else {
            return Vec::new();
        };
        self.spec
            .params
            .table(protocol)
            .into_iter()
            .flat_map(|t| t.renames.iter())
            .filter(|(_, to)| *to == cap)
            .map(|(from, _)| from.as_str())
            .chain(std::iter::once(cap))
            .collect()
    }

    /// A deployment may narrow the support table but never remove the output cap (E-T11-1 ①).
    pub fn deployment_errors(&self, d: &DeploymentParams) -> Vec<SpecError> {
        self.spec
            .protocols
            .declared()
            .flat_map(|protocol| {
                self.cap_aliases(protocol)
                    .into_iter()
                    .filter(|name| d.params_remove.contains(*name))
                    .map(move |name| SpecError::CapRemoved {
                        protocol,
                        name: name.to_owned(),
                    })
            })
            .collect()
    }

    /// The base URL a deployment's calls use (§7.4.7).
    pub fn base_url<'a>(&'a self, deployment: &'a Url) -> Result<&'a Url, OverrideRefused> {
        match self.spec.endpoint.base_url_override {
            BaseUrlOverride::Deployment | BaseUrlOverride::Required => Ok(deployment),
            BaseUrlOverride::Never => match &self.base_url {
                Some(pinned) if pinned == deployment => Ok(pinned),
                _ => Err(OverrideRefused),
            },
        }
    }

    /// The base URL a new deployment gets: the one it supplies, else the spec's own. A spec that
    /// requires the deployment to supply one has no own, so a deployment without it is refused.
    pub fn deployment_base_url(&self, supplied: Option<&Url>) -> Result<Url, BaseUrlMissing> {
        supplied
            .or(self.base_url.as_ref())
            .cloned()
            .ok_or(BaseUrlMissing)
    }

    /// The adapter capabilities of one deployment (§7.2). `params` is the matrix of the
    /// deployment's `protocol` when it names a served one, else of the first served protocol.
    pub fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        let model = model_of(d);
        let native = self.endpoints_for(&model);
        let named = d
            .row
            .protocol
            .as_deref()
            .and_then(|name| SpecProtocol::ALL.into_iter().find(|p| p.name() == name));
        let primary = named
            .filter(|p| native.contains(p.protocol()))
            .or_else(|| native.iter().find_map(SpecProtocol::of));
        let flags = self.flags_of(d.flags);
        let params = primary.map_or_else(ParamMatrix::default, |p| {
            self.param_matrix(p, &model, &d.row.params, flags)
        });
        let source = match self.spec.usage.source {
            UsageSourceSpec::Upstream => UsageSource::Upstream,
            UsageSourceSpec::Estimated => UsageSource::Estimated,
        };
        let max_batch = self
            .spec
            .protocols
            .embeddings
            .as_ref()
            .and_then(|e| e.max_batch);
        let narrowed = d.row.params.embeddings_max_batch.map(|n| n.get());
        Capabilities {
            native,
            params,
            usage_source: native.iter().map(|p| (p, source)).collect(),
            max_batch: match (max_batch, narrowed) {
                (Some(spec), Some(deployment)) => Some(spec.min(deployment)),
                (spec, deployment) => spec.or(deployment),
            },
            tokenizer: self.tokenizer,
            count_tokens_native: self.spec.cost_bound.input == InputSource::CountTokens,
            assistant_prefill: self.spec.capabilities.assistant_prefill,
        }
    }
}

impl ValidatedSpec {
    /// The keys outside the request type's fields a `protocol` request may carry on `d` (user
    /// ruling 122): the protocol's parameter matrix for the deployment's model, the nested keys
    /// its table declares, and on chat the `cache_control` markers of messages and their parts,
    /// which the table's `content` mode keeps or strips (`params::apply_content`). Nothing for a
    /// protocol the spec does not serve.
    pub fn accepted_extra(&self, protocol: Protocol, d: &DeploymentView<'_>) -> BTreeSet<String> {
        let Some(spec_protocol) = SpecProtocol::of(protocol) else {
            return BTreeSet::new();
        };
        let model = model_of(d);
        if !self.endpoints_for(&model).contains(protocol) {
            return BTreeSet::new();
        }
        let flags = self.flags_of(d.flags);
        let mut accepted = self
            .param_matrix(spec_protocol, &model, &d.row.params, flags)
            .supported;
        if let Some(table) = self.spec.params.table(spec_protocol) {
            accepted.extend(table.nested.iter().cloned());
        }
        if spec_protocol == SpecProtocol::Chat {
            accepted.extend(CHAT_CACHE_MARKERS.iter().map(|path| (*path).to_owned()));
        }
        accepted
    }
}

/// The chat `cache_control` markers outside the typed fields, which `params::apply_content`
/// strips unless the spec's content mode preserves them.
const CHAT_CACHE_MARKERS: [&str; 2] = ["messages.cache_control", "messages.content.cache_control"];

/// The upstream model of a deployment, with a wildcard group's capture substituted (§8.4.2.2).
pub(crate) fn model_of<'a>(d: &DeploymentView<'a>) -> Cow<'a, str> {
    match d.captured_model {
        Some(capture) => Cow::Owned(d.row.upstream_model.replace("{capture}", capture)),
        None => Cow::Borrowed(d.row.upstream_model.as_str()),
    }
}

/// One rule violation (§7.4.3); `validate` reports all of them.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, thiserror::Error)]
pub enum SpecError {
    // Rule 1: structure.
    #[error("spec does not parse: {0}")]
    Parse(String),
    #[error("spec cannot be written as canonical TOML: {0}")]
    Canonical(String),
    #[error("unsupported schema_version {0}")]
    UnsupportedSchemaVersion(u32),
    #[error("invalid id `{0}`")]
    InvalidId(String),
    #[error("invalid alias `{0}`")]
    InvalidAlias(String),
    #[error("`{0}` is already a provider id or alias")]
    IdConflict(String),
    // Rule 2: URL.
    #[error("`{0}` is not a valid URL")]
    InvalidUrl(String),
    #[error("base_url must be https")]
    InsecureBaseUrl,
    #[error("endpoint.base_url is required unless base_url_override is `required`")]
    MissingBaseUrl,
    #[error("a spec whose base_url_override is `required` cannot pin an endpoint.base_url")]
    RequiredBaseUrlPinned,
    #[error("allow_private_network is only for built-in local providers")]
    PrivateNetworkNotAllowed,
    #[error("`{0}` has a placeholder other than `{{key}}` in auth.format")]
    Placeholder(String),
    // Rule 3: auth.
    #[error("header `{0}` is set twice")]
    DuplicateHeader(String),
    #[error("static header `{0}` is an auth header")]
    ForbiddenStaticHeader(String),
    #[error("`{0}` looks like a secret")]
    SecretLikeValue(String),
    #[error("auth.{0} is set but the protocol is not declared")]
    AuthWithoutProtocol(SpecProtocol),
    #[error("auth.{0} needs auth.kind = header")]
    ProtocolAuthNotHeader(SpecProtocol),
    #[error(
        "auth.personal_connection is only for built-in specs with a required header key and no base url override"
    )]
    PersonalConnectionNotAllowed,
    // Rule 4: parameters.
    #[error("`{name}` is not a {protocol} parameter")]
    UnknownParam {
        protocol: SpecProtocol,
        name: String,
    },
    #[error(
        "{protocol} nested key `{path}` is not a dotted path of plain names below a field of the request type"
    )]
    InvalidNestedKey {
        protocol: SpecProtocol,
        path: String,
    },
    #[error("`{name}` is a {protocol} field the gateway always forwards, not a parameter")]
    NotAParameter {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("params.{0} is set but the protocol is not declared")]
    ParamsWithoutProtocol(SpecProtocol),
    #[error("params.{0}.content is only applied to chat")]
    ContentUnsupported(SpecProtocol),
    #[error("{protocol} extra parameter `{name}` is not a plain lowercase name")]
    InvalidExtraParamName {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} extra parameter `{name}` is a field the request type already names")]
    ExtraParamShadowsField {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} extra parameter `{name}` has a range that does not fit its type")]
    InvalidExtraParamRange {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} allowed_values key `{name}` is not a parameter or a parameter.member path")]
    InvalidAllowedValuesKey {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} allowed_values `{name}` restricts a parameter the table does not support")]
    AllowedValuesNotSupported {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} requires_capability names `{name}`, which the table does not offer")]
    RequiredCapabilityNotOffered {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("the spec reads the catalog flags but declares no capabilities.unknown_model")]
    UnknownModelProfileMissing,
    #[error("{protocol} allowed_values `{name}` lists no value")]
    AllowedValuesEmpty {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} allowed_values `{name}` lists a value the parameter cannot take")]
    InvalidAllowedValue {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} rename target `{name}` collides with another parameter")]
    RenameConflict {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} `n` in {position} could silently drop choices")]
    NWouldBeDropped {
        protocol: SpecProtocol,
        position: &'static str,
    },
    #[error("{protocol} clamp on `{name}`, which is not numeric")]
    ClampNotNumeric {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} clamp on `{name}`, a limit the client sets; a cap refuses, never clamps")]
    ClampOnLimit {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} clamp on `{name}` has no valid bounds")]
    InvalidClamp {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} fixed value of `{name}` has the wrong type")]
    InvalidFixedValue {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} does not support the output cap parameter, so it cannot be enforced")]
    OutputCapUnsupported { protocol: SpecProtocol },
    #[error("{protocol} output cap `{name}` may be removed")]
    CapRemoved {
        protocol: SpecProtocol,
        name: String,
    },
    #[error("{protocol} {position} on `{name}` may send a cap above the bounded one")]
    CapRaised {
        protocol: SpecProtocol,
        name: String,
        position: &'static str,
    },
    #[error("{protocol} supports `{name}` as a second output cap that is not renamed onto it")]
    UnrenamedCapAlias {
        protocol: SpecProtocol,
        name: String,
    },
    // Rule 5: usage.
    #[error("unknown usage mapping `{0}`")]
    UnknownUsageMapping(String),
    #[error("usage extra `{0}` is not a meter a hook may set")]
    UnknownUsageExtra(String),
    #[error("estimated usage requires {protocol} stream_usage = none")]
    EstimatedWithStreamUsage { protocol: SpecProtocol },
    // Rule 6: errors.
    #[error("unknown error class `{0}`")]
    UnknownErrorClass(String),
    #[error("error rule ({status}, {body_contains:?}) appears twice")]
    DuplicateErrorRule {
        status: u16,
        body_contains: Option<String>,
    },
    // Rule 7: settlement.
    #[error("proven_zero status {0} is not 4xx")]
    ProvenZeroNot4xx(u16),
    #[error("status {0} may follow an executed request")]
    ProvenZeroMayHaveRun(u16),
    #[error("proven_zero_5xx status {0} is not 5xx")]
    ProvenZero5xxNot5xx(u16),
    #[error("proven_zero_5xx needs contract_evidence")]
    ProvenZero5xxWithoutEvidence,
    #[error("proven_zero_5xx needs trust builtin or attested")]
    ProvenZero5xxUntrusted,
    // Rule 8: cost bound.
    #[error("cost_bound.input = count_tokens needs endpoint.paths.count_tokens")]
    CountTokensPathMissing,
    #[error("unknown tokenizer `{0}`")]
    UnknownTokenizer(String),
    // Rule 9: quirks.
    #[error("family compat_quirks needs `quirks`")]
    QuirksMissing,
    #[error("family compat_config may not name `quirks`")]
    QuirksForbidden,
    #[error("quirk hook `{0}` is not registered")]
    UnregisteredQuirk(String),
    #[error("quirk hook `{quirk}` does not cover {protocol}")]
    QuirkProtocolsUncovered {
        quirk: String,
        protocol: SpecProtocol,
    },
    // Rule 10: model rules.
    #[error("model rule glob `{0}` does not compile")]
    InvalidGlob(String),
    // Services.
    #[error("service {0} declares no path in endpoint.paths and names no native implementation")]
    ServiceWithoutPath(SpecService),
    #[error("service {service} cannot be metered in {units:?}")]
    ServiceUnitsNotMetered {
        service: SpecService,
        units: ServiceUnits,
    },
    #[error("service {0} declares chunk_tokens, which only a rerank metered in search_units can")]
    ServiceChunkTokensMisplaced(SpecService),
    #[error("service {0} declares chunk_tokens of zero")]
    ServiceChunkTokensZero(SpecService),
    #[error("service {0} declares a status_map, which only video_create and batches can")]
    ServiceStatusMapMisplaced(SpecService),
    #[error("service video_create or batches declares no status literal that completes a job")]
    ServiceStatusMapWithoutCompleted,
    #[error("service {0} declares a content_path, which only files and video_create can")]
    ServiceContentPathMisplaced(SpecService),
    #[error(
        "service {0} declares a content_path that is not an absolute path with one `{{id}}` segment"
    )]
    ServiceContentPathInvalid(SpecService),
    #[error("model_listing.remote_model_info needs model_listing.kind = openai_models")]
    RemoteModelInfoWithoutListing,
    #[error("service {0} cannot stream")]
    ServiceNotStreamable(SpecService),
    #[error("service {0} names a native implementation, which only a built-in spec may")]
    ServiceNativeUntrusted(SpecService),
    #[error("service {service} names native implementation `{native}`, which is not registered")]
    ServiceNativeUnregistered {
        service: SpecService,
        native: String,
    },
    #[error("native implementation `{native}` does not serve {service}")]
    ServiceNativeMismatch {
        service: SpecService,
        native: String,
    },
    // Appended specs (§7.4.6).
    #[error("an appended spec cannot declare trust builtin")]
    AppendedTrustBuiltin,
    #[error("an appended spec cannot reference a quirk hook, its family must be compat_config")]
    AppendedHook,
}
