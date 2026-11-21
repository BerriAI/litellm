//! The compiled-in implementations of declared services whose upstream wire is not OpenAI or
//! Cohere shaped (design §7.4.2). A built-in spec names one in `[services.*] native`.

mod deepseek_search;
mod fireworks_rerank;
mod json_search;
mod mistral_batches;
mod mistral_moderations;
mod mistral_tts;
mod xai_batches;
mod xai_video;

use json_search::{JsonSearch, QueryField};

use crate::services::ServiceRegistry;

static DEEPSEEK_SEARCH: deepseek_search::DeepseekSearch = deepseek_search::DeepseekSearch;
static FIREWORKS_RERANK: fireworks_rerank::FireworksRerank = fireworks_rerank::FireworksRerank;
static MISTRAL_BATCHES: mistral_batches::MistralBatches = mistral_batches::MistralBatches;
static MISTRAL_MODERATIONS: mistral_moderations::MistralModerations =
    mistral_moderations::MistralModerations;
static MISTRAL_TTS: mistral_tts::MistralTts = mistral_tts::MistralTts;
static XAI_BATCHES: xai_batches::XaiBatches = xai_batches::XaiBatches;
static XAI_VIDEO: xai_video::XaiVideo = xai_video::XaiVideo;

static TAVILY_SEARCH: JsonSearch = JsonSearch {
    query: QueryField::One("query"),
    max_results: Some("max_results"),
    extras: &[
        "search_depth",
        "topic",
        "time_range",
        "include_answer",
        "include_raw_content",
        "include_domains",
        "exclude_domains",
    ],
    required: &[],
    fixed: &[],
    results: "/results",
    id: Some("/request_id"),
};

static EXA_AI_SEARCH: JsonSearch = JsonSearch {
    query: QueryField::One("query"),
    max_results: Some("numResults"),
    extras: &["type", "includeDomains", "excludeDomains", "category"],
    required: &[],
    fixed: &[],
    results: "/results",
    id: Some("/requestId"),
};

static FIRECRAWL_SEARCH: JsonSearch = JsonSearch {
    query: QueryField::One("query"),
    max_results: Some("limit"),
    extras: &[
        "sources",
        "categories",
        "includeDomains",
        "excludeDomains",
        "tbs",
        "location",
        "country",
        "timeout",
    ],
    required: &[],
    fixed: &[],
    results: "/data",
    id: Some("/id"),
};

static LINKUP_SEARCH: JsonSearch = JsonSearch {
    query: QueryField::One("q"),
    max_results: Some("maxResults"),
    extras: &[
        "depth",
        "includeDomains",
        "excludeDomains",
        "fromDate",
        "toDate",
    ],
    required: &["depth"],
    fixed: &[("outputType", "searchResults")],
    results: "/results",
    id: None,
};

static PARALLEL_AI_SEARCH: JsonSearch = JsonSearch {
    query: QueryField::Many("search_queries"),
    max_results: Some("advanced_settings.max_results"),
    extras: &["objective", "mode", "max_chars_total"],
    required: &[],
    fixed: &[],
    results: "/results",
    id: Some("/search_id"),
};

static YOU_COM_SEARCH: JsonSearch = JsonSearch {
    query: QueryField::One("query"),
    max_results: Some("count"),
    extras: &["freshness", "country", "language", "safesearch", "offset"],
    required: &[],
    fixed: &[],
    results: "/results",
    id: Some("/metadata/search_uuid"),
};

static FASTCRW_SEARCH: JsonSearch = JsonSearch {
    query: QueryField::One("query"),
    max_results: Some("limit"),
    extras: &["lang", "tbs", "sources"],
    required: &[],
    fixed: &[],
    results: "/data",
    id: None,
};

pub static SERVICE_IMPLS: ServiceRegistry = phf::phf_map! {
    "deepseek_search" => &DEEPSEEK_SEARCH,
    "fireworks_ai_rerank" => &FIREWORKS_RERANK,
    "mistral_batches" => &MISTRAL_BATCHES,
    "mistral_moderations" => &MISTRAL_MODERATIONS,
    "mistral_tts" => &MISTRAL_TTS,
    "xai_batches" => &XAI_BATCHES,
    "xai_video" => &XAI_VIDEO,
    "tavily_search" => &TAVILY_SEARCH,
    "exa_ai_search" => &EXA_AI_SEARCH,
    "firecrawl_search" => &FIRECRAWL_SEARCH,
    "linkup_search" => &LINKUP_SEARCH,
    "parallel_ai_search" => &PARALLEL_AI_SEARCH,
    "you_com_search" => &YOU_COM_SEARCH,
    "fastcrw_search" => &FASTCRW_SEARCH,
};
