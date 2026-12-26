//! The flat fees a provider charges for a tool it runs beside the tokens, ports of the helpers in
//! `litellm/cost/chat/providers/`: Google Search and Google Maps grounding, the Groq browser tool, xAI and
//! Anthropic web search, and a generated Lyria song. The host reads the counts off the response's usage and the
//! rates off the row. A count is a float because the host multiplies whatever number the usage carries

const GOOGLE_SEARCH_GROUNDING: f64 = 35e-3;
const GOOGLE_MAPS_PER_QUERY: f64 = 14e-3;
const GOOGLE_MAPS_PER_PROMPT: f64 = 25e-3;
/// <https://docs.x.ai/developers/pricing#tools-pricing>
pub const XAI_WEB_SEARCH: f64 = 5.0 / 1000.0;

const PER_PROMPT: &str = "per_prompt";
const PER_QUERY: &str = "per_query";

/// One provider tool fee, as the host states it
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "fee", rename_all = "snake_case"))]
pub enum ProviderToolFee {
    GoogleSearchGrounding {
        requests: f64,
        listed: Option<f64>,
        billing_unit: Option<String>,
    },
    GoogleMapsGrounding {
        requests: f64,
        listed: Option<f64>,
        billing_unit: Option<String>,
    },
    GroqBrowser {
        searches: f64,
        search_rate: f64,
        opens: f64,
        open_rate: f64,
    },
    /// `listed` holds the row's medium, low, and high context prices in that order
    XaiWebSearch {
        calls: f64,
        listed: [Option<f64>; 3],
    },
    AnthropicWebSearch {
        requests: f64,
        listed: Option<f64>,
    },
    GeneratedSong {
        songs: f64,
        per_song: Option<f64>,
        audio_only: bool,
    },
    /// A Replicate model with no price row, billed on how long the GPU ran
    ReplicateRuntime {
        per_second: f64,
        total_time_ms: f64,
        runtime_seconds: f64,
    },
    AzureModelRouter {
        prompt_tokens: f64,
        per_token: Option<f64>,
    },
}

impl ProviderToolFee {
    pub fn cost(&self) -> f64 {
        match self {
            Self::GoogleSearchGrounding {
                requests,
                listed,
                billing_unit,
            } => google_search_grounding_fee(*requests, *listed, billing_unit.as_deref()),
            Self::GoogleMapsGrounding {
                requests,
                listed,
                billing_unit,
            } => google_maps_grounding_fee(*requests, *listed, billing_unit.as_deref()),
            Self::GroqBrowser {
                searches,
                search_rate,
                opens,
                open_rate,
            } => groq_browser_fee(*searches, *search_rate, *opens, *open_rate),
            Self::XaiWebSearch { calls, listed } => xai_web_search_fee(*calls, *listed),
            Self::AnthropicWebSearch { requests, listed } => {
                anthropic_web_search_fee(*requests, *listed)
            }
            Self::GeneratedSong {
                songs,
                per_song,
                audio_only,
            } => generated_song_fee(*songs, *per_song, *audio_only),
            Self::ReplicateRuntime {
                per_second,
                total_time_ms,
                runtime_seconds,
            } => replicate_runtime_fee(*per_second, *total_time_ms, *runtime_seconds),
            Self::AzureModelRouter {
                prompt_tokens,
                per_token,
            } => azure_model_router_fee(*prompt_tokens, *per_token),
        }
    }
}

/// A row's `web_search_billing_unit`, which defaults to one fee per grounded prompt
fn billing_unit(unit: Option<&str>) -> &str {
    unit.filter(|unit| !unit.is_empty()).unwrap_or(PER_PROMPT)
}

/// Grounding with Google Search: one fee per grounded prompt, or per search on a row billed per query
fn google_search_grounding_fee(requests: f64, listed: Option<f64>, unit: Option<&str>) -> f64 {
    let billable = if requests > 0.0 && billing_unit(unit) == PER_PROMPT {
        1.0
    } else {
        requests
    };
    listed.unwrap_or(GOOGLE_SEARCH_GROUNDING) * billable
}

/// Grounding with Google Maps: one fee per grounded prompt, or per Maps query on a row billed per query. Without
/// a listed price the fee is Google's list price for that billing unit
fn google_maps_grounding_fee(requests: f64, listed: Option<f64>, unit: Option<&str>) -> f64 {
    if requests.is_nan() || requests <= 0.0 {
        return 0.0;
    }
    let per_query = billing_unit(unit) == PER_QUERY;
    let default = if per_query {
        GOOGLE_MAPS_PER_QUERY
    } else {
        GOOGLE_MAPS_PER_PROMPT
    };
    listed.unwrap_or(default) * if per_query { requests } else { 1.0 }
}

/// The Groq browser tool: each search at the row's medium context price and each opened page at `open_rate`
fn groq_browser_fee(searches: f64, search_rate: f64, opens: f64, open_rate: f64) -> f64 {
    searches * search_rate + opens * open_rate
}

/// xAI web search: each call at the first of the row's medium, low, and high context prices that is above zero,
/// else at the xAI list price
fn xai_web_search_fee(calls: f64, listed: [Option<f64>; 3]) -> f64 {
    if calls.is_nan() || calls <= 0.0 {
        return 0.0;
    }
    let rate = listed
        .into_iter()
        .flatten()
        .find(|rate| *rate > 0.0)
        .unwrap_or(XAI_WEB_SEARCH);
    rate * calls
}

/// Anthropic web search: each reported request at the row's medium context price, free on a row without one
fn anthropic_web_search_fee(requests: f64, listed: Option<f64>) -> f64 {
    match listed {
        Some(rate) if rate != 0.0 => rate * requests,
        _ => 0.0,
    }
}

/// A Lyria song bills the row's flat per-song price, which only an audio-only row carries
fn generated_song_fee(songs: f64, per_song: Option<f64>, audio_only: bool) -> f64 {
    match per_song {
        Some(rate) if rate != 0.0 && audio_only => rate * songs,
        _ => 0.0,
    }
}

/// The request's measured time when the host has one, else the run the response reports
fn replicate_runtime_fee(per_second: f64, total_time_ms: f64, runtime_seconds: f64) -> f64 {
    if total_time_ms != 0.0 {
        per_second * total_time_ms / 1000.0
    } else {
        per_second * runtime_seconds
    }
}

/// The Model Router's flat fee on every prompt token, on top of the routed model's own price
fn azure_model_router_fee(prompt_tokens: f64, per_token: Option<f64>) -> f64 {
    match per_token {
        Some(rate) if rate > 0.0 => prompt_tokens * rate,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::a_grounded_prompt_bills_once(4.0, Some(0.5), None, 0.5)]
    #[case::per_query_bills_each_search(4.0, Some(0.5), Some("per_query"), 2.0)]
    #[case::no_search_is_free(0.0, Some(0.5), None, 0.0)]
    #[case::an_unlisted_row_bills_the_list_price(
        1.0,
        None,
        Some("per_prompt"),
        GOOGLE_SEARCH_GROUNDING
    )]
    fn google_search_grounding(
        #[case] requests: f64,
        #[case] listed: Option<f64>,
        #[case] unit: Option<&str>,
        #[case] expected: f64,
    ) {
        assert_eq!(
            google_search_grounding_fee(requests, listed, unit),
            expected
        );
    }

    #[rstest]
    #[case::a_grounded_prompt_bills_once(3.0, Some(0.5), None, 0.5)]
    #[case::per_query_bills_each_query(3.0, Some(0.5), Some("per_query"), 1.5)]
    #[case::the_per_prompt_list_price(3.0, None, None, GOOGLE_MAPS_PER_PROMPT)]
    #[case::the_per_query_list_price(3.0, None, Some("per_query"), 3.0 * GOOGLE_MAPS_PER_QUERY)]
    #[case::no_query_is_free(0.0, Some(0.5), Some("per_query"), 0.0)]
    fn google_maps_grounding(
        #[case] requests: f64,
        #[case] listed: Option<f64>,
        #[case] unit: Option<&str>,
        #[case] expected: f64,
    ) {
        assert_eq!(google_maps_grounding_fee(requests, listed, unit), expected);
    }

    #[test]
    fn groq_bills_searches_and_opened_pages_at_their_own_rates() {
        assert_eq!(groq_browser_fee(2.0, 0.5, 3.0, 0.25), 1.75);
    }

    #[rstest]
    #[case::medium_first([Some(0.5), Some(0.25), Some(1.0)], 1.0)]
    #[case::a_zero_price_is_skipped([Some(0.0), None, Some(1.0)], 2.0)]
    #[case::the_list_price_without_one([None, None, None], 2.0 * XAI_WEB_SEARCH)]
    fn xai_web_search(#[case] listed: [Option<f64>; 3], #[case] expected: f64) {
        assert_eq!(xai_web_search_fee(2.0, listed), expected);
    }

    #[rstest]
    #[case::listed(Some(0.5), 1.5)]
    #[case::unlisted(None, 0.0)]
    fn anthropic_web_search(#[case] listed: Option<f64>, #[case] expected: f64) {
        assert_eq!(anthropic_web_search_fee(3.0, listed), expected);
    }

    #[rstest]
    #[case::an_audio_only_row(true, 1.0)]
    #[case::a_row_that_also_returns_images(false, 0.0)]
    fn generated_song(#[case] audio_only: bool, #[case] expected: f64) {
        assert_eq!(generated_song_fee(2.0, Some(0.5), audio_only), expected);
    }

    #[rstest]
    #[case::measured_time_wins(0.0014, 2000.0, 9.0, 0.0014 * 2000.0 / 1000.0)]
    #[case::reported_run(0.0014, 0.0, 9.0, 0.0014 * 9.0)]
    fn replicate_bills_the_measured_time_before_the_reported_run(
        #[case] per_second: f64,
        #[case] total_time_ms: f64,
        #[case] runtime_seconds: f64,
        #[case] expected: f64,
    ) {
        assert_eq!(
            replicate_runtime_fee(per_second, total_time_ms, runtime_seconds),
            expected
        );
    }

    #[rstest]
    #[case::listed(Some(1e-7), 1000.0 * 1e-7)]
    #[case::unlisted(None, 0.0)]
    #[case::free(Some(0.0), 0.0)]
    #[case::negative(Some(-1e-7), 0.0)]
    fn the_model_router_fee_needs_a_positive_rate(
        #[case] per_token: Option<f64>,
        #[case] expected: f64,
    ) {
        assert_eq!(azure_model_router_fee(1000.0, per_token), expected);
    }
}
