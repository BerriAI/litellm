//! The compiled-in implementations of declared services whose upstream wire is not OpenAI or
//! Cohere shaped (design §7.4.2). A built-in spec names one in `[services.*] native`.

mod deepseek_search;
mod fireworks_rerank;
mod mistral_batches;
mod mistral_moderations;
mod mistral_tts;

use crate::services::ServiceRegistry;

static DEEPSEEK_SEARCH: deepseek_search::DeepseekSearch = deepseek_search::DeepseekSearch;
static FIREWORKS_RERANK: fireworks_rerank::FireworksRerank = fireworks_rerank::FireworksRerank;
static MISTRAL_BATCHES: mistral_batches::MistralBatches = mistral_batches::MistralBatches;
static MISTRAL_MODERATIONS: mistral_moderations::MistralModerations =
    mistral_moderations::MistralModerations;
static MISTRAL_TTS: mistral_tts::MistralTts = mistral_tts::MistralTts;

pub static SERVICE_IMPLS: ServiceRegistry = phf::phf_map! {
    "deepseek_search" => &DEEPSEEK_SEARCH,
    "fireworks_ai_rerank" => &FIREWORKS_RERANK,
    "mistral_batches" => &MISTRAL_BATCHES,
    "mistral_moderations" => &MISTRAL_MODERATIONS,
    "mistral_tts" => &MISTRAL_TTS,
};
