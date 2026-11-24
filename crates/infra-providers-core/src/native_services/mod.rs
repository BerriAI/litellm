//! The compiled-in implementations of declared services whose upstream wire is not OpenAI or
//! Cohere shaped (design §7.4.2). A built-in spec names one in `[services.*] native`.

mod cloudflare_run;
mod deepseek_search;
mod fireworks_rerank;
mod mistral_batches;
mod mistral_moderations;
mod mistral_tts;
mod typesafe_decisions;
mod xai_batches;
mod xai_video;

use crate::services::ServiceRegistry;
use crate::spec::SpecService;

static CLOUDFLARE_DECISIONS: cloudflare_run::CloudflareRun =
    cloudflare_run::CloudflareRun(SpecService::Decisions);
static CLOUDFLARE_EXTRACTION: cloudflare_run::CloudflareRun =
    cloudflare_run::CloudflareRun(SpecService::Extraction);
static DEEPSEEK_SEARCH: deepseek_search::DeepseekSearch = deepseek_search::DeepseekSearch;
static FIREWORKS_RERANK: fireworks_rerank::FireworksRerank = fireworks_rerank::FireworksRerank;
static MISTRAL_BATCHES: mistral_batches::MistralBatches = mistral_batches::MistralBatches;
static MISTRAL_MODERATIONS: mistral_moderations::MistralModerations =
    mistral_moderations::MistralModerations;
static MISTRAL_TTS: mistral_tts::MistralTts = mistral_tts::MistralTts;
static TYPESAFE_DECISIONS: typesafe_decisions::TypesafeDecisions =
    typesafe_decisions::TypesafeDecisions;
static XAI_BATCHES: xai_batches::XaiBatches = xai_batches::XaiBatches;
static XAI_VIDEO: xai_video::XaiVideo = xai_video::XaiVideo;

pub static SERVICE_IMPLS: ServiceRegistry = phf::phf_map! {
    "cloudflare_decisions" => &CLOUDFLARE_DECISIONS,
    "cloudflare_extraction" => &CLOUDFLARE_EXTRACTION,
    "deepseek_search" => &DEEPSEEK_SEARCH,
    "fireworks_ai_rerank" => &FIREWORKS_RERANK,
    "mistral_batches" => &MISTRAL_BATCHES,
    "mistral_moderations" => &MISTRAL_MODERATIONS,
    "mistral_tts" => &MISTRAL_TTS,
    "typesafe_decisions" => &TYPESAFE_DECISIONS,
    "xai_batches" => &XAI_BATCHES,
    "xai_video" => &XAI_VIDEO,
};
