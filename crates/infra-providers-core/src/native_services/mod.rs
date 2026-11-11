//! The compiled-in implementations of declared services whose upstream wire is not OpenAI or
//! Cohere shaped (design §7.4.2). A built-in spec names one in `[services.*] native`.

mod fireworks_rerank;
mod mistral_moderations;
mod mistral_tts;

use crate::services::ServiceRegistry;

static FIREWORKS_RERANK: fireworks_rerank::FireworksRerank = fireworks_rerank::FireworksRerank;
static MISTRAL_MODERATIONS: mistral_moderations::MistralModerations =
    mistral_moderations::MistralModerations;
static MISTRAL_TTS: mistral_tts::MistralTts = mistral_tts::MistralTts;

pub static SERVICE_IMPLS: ServiceRegistry = phf::phf_map! {
    "fireworks_ai_rerank" => &FIREWORKS_RERANK,
    "mistral_moderations" => &MISTRAL_MODERATIONS,
    "mistral_tts" => &MISTRAL_TTS,
};
