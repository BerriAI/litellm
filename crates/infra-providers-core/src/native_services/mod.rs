//! The compiled-in implementations of declared services whose upstream wire is not OpenAI or
//! Cohere shaped (design §7.4.2). A built-in spec names one in `[services.*] native`.

mod azure_speech;
mod black_forest_labs_images;
mod cloudflare_run;
mod dashscope_images;
mod dashscope_rerank;
mod dashscope_tts;
mod dashscope_video;
mod databricks_decisions;
mod dataforseo_search;
mod deepgram_transcription;
mod deepinfra_rerank;
mod deepseek_search;
mod duckduckgo_search;
mod edit_wire;
mod elevenlabs_speech;
mod elevenlabs_transcription;
mod fal_ai_images;
mod fireworks_rerank;
mod google_pse_search;
mod hosted_vllm_video;
mod huggingface_rerank;
mod image_fields;
mod json_search;
mod list_rerank;
mod minimax_tts;
mod minimax_video;
mod mistral_batches;
mod mistral_moderations;
mod mistral_tts;
mod nvidia_nim_rerank;
mod openrouter_images;
mod rerank_wire;
mod runwayml_images;
mod soniox_transcription;
mod stability_images;
mod subtitles;
mod tencent_images;
mod topaz_variations;
mod typesafe_decisions;
mod video_wire;
mod volcengine_video;
mod xai_batches;
mod xai_video;

use image_fields::ImageFields;
use json_search::{GetSearch, JsonSearch};

use crate::services::ServiceRegistry;
use crate::spec::SpecService;

static CLOUDFLARE_DECISIONS: cloudflare_run::CloudflareRun =
    cloudflare_run::CloudflareRun(SpecService::Decisions);
static CLOUDFLARE_EXTRACTION: cloudflare_run::CloudflareRun =
    cloudflare_run::CloudflareRun(SpecService::Extraction);
static DATABRICKS_DECISIONS: databricks_decisions::DatabricksDecisions =
    databricks_decisions::DatabricksDecisions;
static BLACK_FOREST_LABS_IMAGES: black_forest_labs_images::BlackForestLabsImages =
    black_forest_labs_images::BlackForestLabsImages;
static DATAFORSEO_SEARCH: dataforseo_search::DataforseoSearch = dataforseo_search::DataforseoSearch;
static AZURE_SPEECH: azure_speech::AzureSpeech = azure_speech::AzureSpeech;
static DEEPGRAM_TRANSCRIPTION: deepgram_transcription::DeepgramTranscription =
    deepgram_transcription::DeepgramTranscription;
static ELEVENLABS_SPEECH: elevenlabs_speech::ElevenLabsSpeech = elevenlabs_speech::ElevenLabsSpeech;
static ELEVENLABS_TRANSCRIPTION: elevenlabs_transcription::ElevenLabsTranscription =
    elevenlabs_transcription::ElevenLabsTranscription;
static DEEPSEEK_SEARCH: deepseek_search::DeepseekSearch = deepseek_search::DeepseekSearch;
static DUCKDUCKGO_SEARCH: duckduckgo_search::DuckDuckGoSearch = duckduckgo_search::DuckDuckGoSearch;
static FAL_AI_IMAGES: fal_ai_images::FalAiImages = fal_ai_images::FalAiImages;
static FIREWORKS_RERANK: fireworks_rerank::FireworksRerank = fireworks_rerank::FireworksRerank;
static GOOGLE_PSE_SEARCH: google_pse_search::GooglePseSearch = google_pse_search::GooglePseSearch;
static MISTRAL_BATCHES: mistral_batches::MistralBatches = mistral_batches::MistralBatches;
static DEEPINFRA_RERANK: deepinfra_rerank::DeepinfraRerank = deepinfra_rerank::DeepinfraRerank;
static HUGGINGFACE_RERANK: huggingface_rerank::HuggingfaceRerank =
    huggingface_rerank::HuggingfaceRerank;
static MISTRAL_MODERATIONS: mistral_moderations::MistralModerations =
    mistral_moderations::MistralModerations;
static MISTRAL_TTS: mistral_tts::MistralTts = mistral_tts::MistralTts;
static RUNWAYML_IMAGES: runwayml_images::RunwaymlImages = runwayml_images::RunwaymlImages;
static SONIOX_TRANSCRIPTION: soniox_transcription::SonioxTranscription =
    soniox_transcription::SonioxTranscription;
static STABILITY_IMAGES: stability_images::StabilityImages = stability_images::StabilityImages;
static TOPAZ_VARIATIONS: topaz_variations::TopazVariations = topaz_variations::TopazVariations;
static TYPESAFE_DECISIONS: typesafe_decisions::TypesafeDecisions =
    typesafe_decisions::TypesafeDecisions;
static XAI_BATCHES: xai_batches::XaiBatches = xai_batches::XaiBatches;
static VOYAGE_RERANK: list_rerank::ListRerank = list_rerank::ListRerank {
    top: "top_k",
    results: "/data",
};
static INFINITY_RERANK: list_rerank::ListRerank = list_rerank::ListRerank {
    top: "top_n",
    results: "/results",
};
static XAI_VIDEO: xai_video::XaiVideo = xai_video::XaiVideo;
static DASHSCOPE_IMAGES: dashscope_images::DashscopeImages = dashscope_images::DashscopeImages;
static DASHSCOPE_IMAGE_EDIT: dashscope_images::DashscopeImageEdit =
    dashscope_images::DashscopeImageEdit;
static DASHSCOPE_TTS: dashscope_tts::DashscopeTts = dashscope_tts::DashscopeTts;
static DASHSCOPE_RERANK: dashscope_rerank::DashscopeRerank = dashscope_rerank::DashscopeRerank;
static MINIMAX_TTS: minimax_tts::MinimaxTts = minimax_tts::MinimaxTts;
static OPENROUTER_IMAGES: openrouter_images::OpenrouterImages = openrouter_images::OpenrouterImages;
static OPENROUTER_IMAGE_EDIT: openrouter_images::OpenrouterImageEdit =
    openrouter_images::OpenrouterImageEdit;
static TENCENT_IMAGES: tencent_images::TencentImages = tencent_images::TencentImages;
static TENCENT_IMAGE_EDIT: tencent_images::TencentImageEdit = tencent_images::TencentImageEdit;
static MINIMAX_VIDEO: minimax_video::MinimaxVideo = minimax_video::MinimaxVideo;
static DASHSCOPE_VIDEO: dashscope_video::DashscopeVideo = dashscope_video::DashscopeVideo;
static VOLCENGINE_VIDEO: volcengine_video::VolcengineVideo = volcengine_video::VolcengineVideo;
static HOSTED_VLLM_VIDEO: hosted_vllm_video::HostedVllmVideo = hosted_vllm_video::HostedVllmVideo;
static NVIDIA_NIM_RERANK: nvidia_nim_rerank::NvidiaNimRerank = nvidia_nim_rerank::NvidiaNimRerank;

/// The OpenAI image fields each vendor takes besides `model` and `prompt`, as its reference
/// declares them.
static COMETAPI_IMAGES: ImageFields = ImageFields {
    service: SpecService::ImagesGenerate,
    fields: &["n", "quality", "response_format", "size", "style"],
};
static MODELSCOPE_IMAGES: ImageFields = ImageFields {
    service: SpecService::ImagesGenerate,
    fields: &["n", "size", "response_format", "user"],
};
static EDENAI_IMAGES: ImageFields = ImageFields {
    service: SpecService::ImagesGenerate,
    fields: &[
        "background",
        "moderation",
        "n",
        "output_compression",
        "output_format",
        "quality",
        "response_format",
        "size",
        "style",
        "user",
    ],
};
/// vLLM-Omni takes the OpenAI edit fields but `mask`, `quality` and `input_fidelity`.
static HOSTED_VLLM_IMAGE_EDIT: ImageFields = ImageFields {
    service: SpecService::ImagesEdit,
    fields: &["background", "n", "response_format", "size", "user"],
};

/// `search_depth` is fixed to the basic tier, the vendor prices the advanced one higher; the answer
/// and raw content options are not passed either.
static TAVILY_SEARCH: JsonSearch = JsonSearch {
    query: "query",
    query_list: false,
    max_results: "max_results",
    max_results_cap: 20,
    extras: &["topic", "time_range", "include_domains", "exclude_domains"],
    fixed: &[("search_depth", "basic")],
    results: "/results",
    id: Some("/request_id"),
};

/// The `type` of search and the contents options move the vendor's price and are not passed.
static EXA_AI_SEARCH: JsonSearch = JsonSearch {
    query: "query",
    query_list: false,
    max_results: "numResults",
    max_results_cap: 10,
    extras: &["includeDomains", "excludeDomains"],
    fixed: &[],
    results: "/results",
    id: Some("/requestId"),
};

/// The sources (images and news cost more than web), `categories` and `scrapeOptions` are not
/// passed.
static FIRECRAWL_SEARCH: JsonSearch = JsonSearch {
    query: "query",
    query_list: false,
    max_results: "limit",
    max_results_cap: 10,
    extras: &[
        "includeDomains",
        "excludeDomains",
        "tbs",
        "location",
        "country",
    ],
    fixed: &[],
    results: "/data",
    id: Some("/id"),
};

/// `depth` is fixed to `standard`, the vendor prices `deep` higher.
static LINKUP_SEARCH: JsonSearch = JsonSearch {
    query: "q",
    query_list: false,
    max_results: "maxResults",
    max_results_cap: 10,
    extras: &["includeDomains", "excludeDomains", "fromDate", "toDate"],
    fixed: &[("outputType", "searchResults"), ("depth", "standard")],
    results: "/results",
    id: None,
};

static YOU_COM_SEARCH: JsonSearch = JsonSearch {
    query: "query",
    query_list: false,
    max_results: "count",
    max_results_cap: 10,
    extras: &["freshness", "country", "language", "safesearch", "offset"],
    fixed: &[],
    results: "/results",
    id: Some("/metadata/search_uuid"),
};

/// The count is capped at the page's default.
static FASTCRW_SEARCH: JsonSearch = JsonSearch {
    query: "query",
    query_list: false,
    max_results: "limit",
    max_results_cap: 5,
    extras: &["lang", "tbs"],
    fixed: &[],
    results: "/data",
    id: None,
};

/// `mode` is fixed to `fast`, the vendor's pricing page puts turbo and fast at one fifth of basic and
/// advanced (the default) and charges for results beyond the first ten, so the count is capped at
/// ten. `max_chars_total` is not passed, the page does not price it.
static PARALLEL_AI_SEARCH: JsonSearch = JsonSearch {
    query: "search_queries",
    query_list: true,
    max_results: "advanced_settings.max_results",
    max_results_cap: 10,
    extras: &["objective"],
    fixed: &[("mode", "fast")],
    results: "/results",
    id: Some("/search_id"),
};

static SERPER_SEARCH: JsonSearch = JsonSearch {
    query: "q",
    query_list: false,
    max_results: "num",
    max_results_cap: 10,
    extras: &["gl", "hl", "location", "tbs", "autocorrect", "page"],
    fixed: &[],
    results: "/organic",
    id: None,
};

static NIMBLE_SEARCH: JsonSearch = JsonSearch {
    query: "query",
    query_list: false,
    max_results: "max_results",
    max_results_cap: 10,
    extras: &[],
    fixed: &[],
    results: "/results",
    id: None,
};

static BRAVE_SEARCH: GetSearch = GetSearch(JsonSearch {
    query: "q",
    query_list: false,
    max_results: "count",
    max_results_cap: 20,
    extras: &[
        "search_lang",
        "ui_lang",
        "freshness",
        "safesearch",
        "spellcheck",
        "offset",
        "units",
        "text_decorations",
    ],
    fixed: &[],
    results: "/web/results",
    id: None,
});

static SEARCHAPI_SEARCH: GetSearch = GetSearch(JsonSearch {
    query: "q",
    query_list: false,
    max_results: "num",
    max_results_cap: 10,
    extras: &[
        "device",
        "location",
        "gl",
        "hl",
        "lr",
        "cr",
        "nfpr",
        "filter",
        "safe",
        "time_period",
        "time_period_min",
        "time_period_max",
        "page",
    ],
    fixed: &[("engine", "google")],
    results: "/organic_results",
    id: None,
});

static SEARXNG_SEARCH: GetSearch = GetSearch(JsonSearch {
    query: "q",
    query_list: false,
    max_results: "",
    max_results_cap: 0,
    extras: &[
        "categories",
        "engines",
        "language",
        "pageno",
        "time_range",
        "safesearch",
    ],
    fixed: &[("format", "json")],
    results: "/results",
    id: None,
});

static TINYFISH_SEARCH: GetSearch = GetSearch(JsonSearch {
    query: "query",
    query_list: false,
    max_results: "",
    max_results_cap: 0,
    extras: &["location", "page"],
    fixed: &[],
    results: "/results",
    id: None,
});

static APISERPENT_SEARCH: GetSearch = GetSearch(JsonSearch {
    query: "q",
    query_list: false,
    max_results: "num",
    max_results_cap: 10,
    extras: &["freshness", "safe", "language"],
    fixed: &[("engine", "google"), ("format", "full")],
    results: "/results/organic",
    id: None,
});

pub static SERVICE_IMPLS: ServiceRegistry = phf::phf_map! {
    "azure_speech" => &AZURE_SPEECH,
    "black_forest_labs_images" => &BLACK_FOREST_LABS_IMAGES,
    "cloudflare_decisions" => &CLOUDFLARE_DECISIONS,
    "cloudflare_extraction" => &CLOUDFLARE_EXTRACTION,
    "databricks_decisions" => &DATABRICKS_DECISIONS,
    "dataforseo_search" => &DATAFORSEO_SEARCH,
    "deepgram_transcription" => &DEEPGRAM_TRANSCRIPTION,
    "deepseek_search" => &DEEPSEEK_SEARCH,
    "duckduckgo_search" => &DUCKDUCKGO_SEARCH,
    "elevenlabs_speech" => &ELEVENLABS_SPEECH,
    "elevenlabs_transcription" => &ELEVENLABS_TRANSCRIPTION,
    "fal_ai_images" => &FAL_AI_IMAGES,
    "fireworks_ai_rerank" => &FIREWORKS_RERANK,
    "google_pse_search" => &GOOGLE_PSE_SEARCH,
    "deepinfra_rerank" => &DEEPINFRA_RERANK,
    "huggingface_rerank" => &HUGGINGFACE_RERANK,
    "mistral_batches" => &MISTRAL_BATCHES,
    "mistral_moderations" => &MISTRAL_MODERATIONS,
    "mistral_tts" => &MISTRAL_TTS,
    "runwayml_images" => &RUNWAYML_IMAGES,
    "soniox_transcription" => &SONIOX_TRANSCRIPTION,
    "stability_images" => &STABILITY_IMAGES,
    "topaz_variations" => &TOPAZ_VARIATIONS,
    "typesafe_decisions" => &TYPESAFE_DECISIONS,
    "xai_batches" => &XAI_BATCHES,
    "voyage_rerank" => &VOYAGE_RERANK,
    "infinity_rerank" => &INFINITY_RERANK,
    "xai_video" => &XAI_VIDEO,
    "dashscope_video" => &DASHSCOPE_VIDEO,
    "dashscope_images" => &DASHSCOPE_IMAGES,
    "dashscope_image_edit" => &DASHSCOPE_IMAGE_EDIT,
    "dashscope_rerank" => &DASHSCOPE_RERANK,
    "dashscope_tts" => &DASHSCOPE_TTS,
    "minimax_tts" => &MINIMAX_TTS,
    "openrouter_images" => &OPENROUTER_IMAGES,
    "openrouter_image_edit" => &OPENROUTER_IMAGE_EDIT,
    "tencent_images" => &TENCENT_IMAGES,
    "tencent_image_edit" => &TENCENT_IMAGE_EDIT,
    "minimax_video" => &MINIMAX_VIDEO,
    "volcengine_video" => &VOLCENGINE_VIDEO,
    "hosted_vllm_video" => &HOSTED_VLLM_VIDEO,
    "hosted_vllm_image_edit" => &HOSTED_VLLM_IMAGE_EDIT,
    "nvidia_nim_rerank" => &NVIDIA_NIM_RERANK,
    "cometapi_images" => &COMETAPI_IMAGES,
    "modelscope_images" => &MODELSCOPE_IMAGES,
    "edenai_images" => &EDENAI_IMAGES,
    "tavily_search" => &TAVILY_SEARCH,
    "exa_ai_search" => &EXA_AI_SEARCH,
    "firecrawl_search" => &FIRECRAWL_SEARCH,
    "linkup_search" => &LINKUP_SEARCH,
    "parallel_ai_search" => &PARALLEL_AI_SEARCH,
    "you_com_search" => &YOU_COM_SEARCH,
    "fastcrw_search" => &FASTCRW_SEARCH,
    "serper_search" => &SERPER_SEARCH,
    "nimble_search" => &NIMBLE_SEARCH,
    "brave_search" => &BRAVE_SEARCH,
    "searchapi_search" => &SEARCHAPI_SEARCH,
    "searxng_search" => &SEARXNG_SEARCH,
    "tinyfish_search" => &TINYFISH_SEARCH,
    "apiserpent_search" => &APISERPENT_SEARCH,
};
