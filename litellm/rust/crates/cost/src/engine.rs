//! The query engine: `price` hands each `PriceQuery` to its kind's handler, the way router-core runs one step per
//! module. A kind without a handler answers `NotPorted`, so its caller keeps pricing it the old way until it moves

use crate::query::PriceQuery;
use crate::receipt::PriceOutcome;
use crate::row::RowSource;
use crate::{
    assistant_tools, batch, decisions, guardrail, image, ocr, rerank, search, session, speech,
    tokens, tools, transcription, vector_store, video,
};

pub fn price(source: &impl RowSource, query: &PriceQuery) -> PriceOutcome {
    match query {
        PriceQuery::Tokens(tokens) => tokens::price(source, tokens),
        PriceQuery::GenericTokens(tokens) => tokens::price_override_row(source, tokens),
        PriceQuery::Decisions(tokens) => decisions::price(source, tokens),
        PriceQuery::Image(image) => image::price(source, image),
        PriceQuery::Speech(speech) => speech::price(source, speech),
        PriceQuery::Transcription(transcription) => transcription::price(source, transcription),
        PriceQuery::Ocr(ocr) => ocr::price(source, ocr),
        PriceQuery::Rerank(rerank) => rerank::price(source, rerank),
        PriceQuery::Search(search) => search::price(source, search),
        PriceQuery::Video(video) => video::price(source, video),
        PriceQuery::Guardrail(guardrail) => guardrail::price(source, guardrail),
        PriceQuery::A2a(a2a) => tools::price_a2a(source, a2a),
        PriceQuery::Mcp(mcp) => tools::price_mcp(source, mcp),
        PriceQuery::VectorStoreSearch(search) => vector_store::price(source, search),
        PriceQuery::AssistantTools(tools) => assistant_tools::price(source, tools),
        PriceQuery::BatchLine(tokens) => batch::price(source, tokens),
        PriceQuery::Session(session) => session::price(source, session),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::query::Provider;
    use crate::testing::{TestSource, text_row, tokens_query, usage};

    #[rstest]
    fn the_tokens_kind_is_priced() {
        let source = TestSource::with_row("claude", text_row(1.0, 2.0));
        let query = PriceQuery::Tokens(Box::new(tokens_query(
            Provider::Anthropic,
            "claude",
            usage(3, 4),
        )));
        let PriceOutcome::Priced(receipt) = price(&source, &query) else {
            panic!("a priced row prices");
        };
        assert_eq!(receipt.total, 11.0);
    }
}

#[cfg(test)]
mod parity {
    //! Parity with Python's calculators for the kinds billed by counted units. `fixtures/units_parity.json` was
    //! captured once from Python (`LITELLM_LOCAL_MODEL_COST_MAP=True`): each case holds the row it priced, what the
    //! call reported, and the cost Python returned. A case Python raised on must not price here

    use std::time::Duration;

    use rstest::rstest;
    use serde_json::Value;

    use super::price;
    use crate::assistant_tools::{AssistantToolsQuery, ComputerUse, Defaults, Storage};
    use crate::guardrail::{GuardrailQuery, UnitUsage};
    use crate::image::{ImageQuery, PixelSize};
    use crate::money::UnitPrice;
    use crate::ocr::OcrQuery;
    use crate::query::{Header, PriceQuery, Provider, ReportedCost};
    use crate::receipt::PriceOutcome;
    use crate::rerank::{RerankBilledUnits, RerankQuery};
    use crate::search::SearchQuery;
    use crate::speech::SpeechQuery;
    use crate::testing::{TestSource, candidate, fixture_row, header};
    use crate::tools::{A2aQuery, A2aTokens, McpQuery};
    use crate::transcription::TranscriptionQuery;
    use crate::video::VideoQuery;

    const FIXTURE: &str = include_str!("../fixtures/units_parity.json");

    fn case(kind: &str, name: &str) -> Value {
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["kind"] == kind && case["name"] == name)
            .unwrap_or_else(|| panic!("no fixture case {kind} {name}"))
            .clone()
    }

    fn stated(header: Header, cost: &Value) -> Header {
        Header {
            reported: cost.as_f64().map(|usd| ReportedCost {
                source: "response_cost".into(),
                usd,
            }),
            ..header
        }
    }

    fn rate(value: &Value) -> Option<UnitPrice> {
        value.as_f64().and_then(UnitPrice::new)
    }

    fn query(kind: &str, case: &Value, header: Header) -> PriceQuery {
        match kind {
            "ocr" => PriceQuery::Ocr(Box::new(OcrQuery {
                header,
                pages_processed: case["pages_processed"].as_u64(),
                annotation_pages: case["annotation_pages"].as_u64().unwrap_or(0),
                credits: case["credits"].as_f64(),
                batch: case["batch"] == true,
            })),
            "search" => PriceQuery::Search(Box::new(SearchQuery {
                header,
                mode: case["mode"].as_str().map(Into::into),
                queries: case["queries"].as_u64().unwrap(),
                max_results: case["max_results"].as_u64(),
                additional_results: case["additional_results"].as_u64().unwrap_or(0),
                additional_result_default: case["additional_result_default"]
                    .as_f64()
                    .and_then(UnitPrice::new),
                configured_cost_per_query: None,
            })),
            "rerank" => PriceQuery::Rerank(Box::new(RerankQuery {
                header,
                billed_units: case["billed_units"]
                    .as_object()
                    .map(|units| RerankBilledUnits {
                        search_units: units.get("search_units").and_then(Value::as_u64),
                        input_tokens: units.get("input_tokens").and_then(Value::as_u64),
                        total_tokens: units.get("total_tokens").and_then(Value::as_u64),
                    }),
            })),
            "speech" => PriceQuery::Speech(Box::new(SpeechQuery {
                header,
                prompt_characters: Some(case["prompt_characters"].as_u64().unwrap_or(0)),
                usage: case.get("usage").map_or_else(Default::default, |usage| {
                    let tokens = |key: &str| usage[key].as_u64().unwrap_or(0);
                    crate::query::TokenUsage {
                        prompt_tokens: tokens("text"),
                        input: crate::query::Modalities {
                            text: tokens("text"),
                            ..Default::default()
                        },
                        output: crate::query::Modalities {
                            text: tokens("output_text"),
                            audio: tokens("output_audio"),
                            ..Default::default()
                        },
                        ..Default::default()
                    }
                }),
            })),
            "transcription" => PriceQuery::Transcription(Box::new(TranscriptionQuery {
                header,
                duration: Duration::from_secs_f64(case["seconds"].as_f64().unwrap()),
                reports_tokens: case.get("usage").is_some(),
                usage: case.get("usage").map_or_else(Default::default, |usage| {
                    let tokens = |key: &str| usage[key].as_u64().unwrap_or(0);
                    crate::query::TokenUsage {
                        prompt_tokens: tokens("text") + tokens("audio"),
                        input: crate::query::Modalities {
                            text: tokens("text"),
                            audio: tokens("audio"),
                            ..Default::default()
                        },
                        output: crate::query::Modalities {
                            text: tokens("output_text"),
                            ..Default::default()
                        },
                        ..Default::default()
                    }
                }),
                addons: Vec::new(),
            })),
            "video" => {
                let usage = &case["usage"];
                PriceQuery::Video(Box::new(VideoQuery {
                    header: stated(header, &usage["provider_reported_cost_usd"]),
                    duration: usage["duration_seconds"]
                        .as_f64()
                        .map(Duration::from_secs_f64),
                    resolution: usage["video_resolution"].as_str().map(Into::into),
                    video_count: usage["video_count"].as_u64(),
                    billable_input_images: 0,
                }))
            }
            "image" => PriceQuery::Image(Box::new(ImageQuery {
                header,
                images: case["n"].as_u64(),
                returned_images: case["returned_images"].as_u64().unwrap_or(0),
                billable_input_images: case["billable_input_images"].as_u64().unwrap_or(0),
                quality: case["quality"].as_str().map(Into::into),
                resolution: case["resolution"].as_str().map(Into::into),
                edit: case["edit"] == true,
                svg_authoring: false,
                first_listed_unit: false,
                flat_price_per_image: false,
                own_prices_only: false,
                steps: case["steps"].as_u64(),
                reports_billable_units: case["reports_billable_units"] == true,
                ratio: case["ratio"].as_str().map(Into::into),
                requested_size: case["requested_size"]
                    .as_str()
                    .or(case["size"].as_str())
                    .map(Into::into),
                returned: case["returned"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|image| crate::image::ReturnedImage {
                        size: image["size"].as_str().map(Into::into),
                        layer: image["layer"] == true,
                    })
                    .collect(),
                tokens: case.get("usage").map(|usage| {
                    let tokens = |key: &str| usage[key].as_u64().unwrap_or(0);
                    crate::image::ImageTokens {
                        usage: crate::query::TokenUsage {
                            prompt_tokens: tokens("text") + tokens("image"),
                            input: crate::query::Modalities {
                                text: tokens("text"),
                                image: tokens("image"),
                                ..Default::default()
                            },
                            output: crate::query::Modalities {
                                text: tokens("output_text"),
                                image: tokens("output_image"),
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                        unitemized_output: tokens("unitemized_output"),
                        itemized: usage["itemized"] == true,
                    }
                }),
                size: case["size"].as_str().map(|size| {
                    let (height, width) = size.split_once('x').unwrap();
                    PixelSize {
                        height: height.parse().unwrap(),
                        width: width.parse().unwrap(),
                    }
                }),
            })),
            "guardrail" => PriceQuery::Guardrail(Box::new(GuardrailQuery {
                header,
                usage_units: case["usage_units"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|usage| UnitUsage {
                        unit: usage[0].as_str().unwrap().into(),
                        units: usage[1].as_u64().unwrap(),
                    })
                    .collect(),
            })),
            kind @ ("batch" | "chat") => {
                let tokens = |key: &str| case["usage"][key].as_u64().unwrap_or(0);
                let wrap = match kind {
                    "batch" => PriceQuery::BatchLine,
                    _ => PriceQuery::Tokens,
                };
                wrap(Box::new(crate::query::TokensQuery {
                    header,
                    usage: crate::query::TokenUsage {
                        prompt_tokens: tokens("text")
                            + tokens("audio")
                            + tokens("cache_read")
                            + tokens("cache_write"),
                        input: crate::query::Modalities {
                            text: tokens("text"),
                            audio: tokens("audio"),
                            ..Default::default()
                        },
                        cache_read: crate::query::CacheReads {
                            text: tokens("cache_read"),
                            ..Default::default()
                        },
                        cache_write: crate::query::CacheWrites {
                            default: tokens("cache_write"),
                            ..Default::default()
                        },
                        output: crate::query::Modalities {
                            text: tokens("output_text"),
                            image: tokens("output_image"),
                            ..Default::default()
                        },
                        reasoning: tokens("reasoning"),
                        citation: tokens("citation"),
                        web_search: std::num::NonZeroU64::new(tokens("searches")).map(|_| {
                            crate::query::WebSearchUse {
                                requests: tokens("searches"),
                                context: None,
                            }
                        }),
                        ..Default::default()
                    },
                    requested_model: None,
                }))
            }
            "assistant_tools" => {
                let params = &case["params"];
                let default = |key: &str| rate(&case["defaults"][key]).unwrap();
                let listed = header.candidates.first().cloned();
                let by_container = case["priced_by_container_row"] == true;
                PriceQuery::AssistantTools(Box::new(AssistantToolsQuery {
                    header: Header {
                        candidates: listed
                            .iter()
                            .map(|listed| match by_container {
                                true => candidate(listed.provider.clone(), "capture/unlisted"),
                                false => listed.clone(),
                            })
                            .collect(),
                        ..header
                    },
                    vector_store: params["vector_store_usage"]
                        .as_object()
                        .map(|used| Storage {
                            gigabytes: used["storage_gb"].as_f64().unwrap(),
                            days: used["days"].as_f64().unwrap(),
                        }),
                    computer_use: ComputerUse {
                        input_tokens: params["computer_use_usage"]["input_tokens"]
                            .as_u64()
                            .unwrap_or(0),
                        output_tokens: params["computer_use_usage"]["output_tokens"]
                            .as_u64()
                            .unwrap_or(0),
                    },
                    code_interpreter_sessions: params["code_interpreter_sessions"]
                        .as_u64()
                        .unwrap_or(0),
                    container: listed.filter(|_| by_container),
                    defaults: Defaults {
                        vector_store_per_gb_per_day: default("vector_store_per_gb_per_day"),
                        computer_use_input_per_1k_tokens: default(
                            "computer_use_input_per_1k_tokens",
                        ),
                        computer_use_output_per_1k_tokens: default(
                            "computer_use_output_per_1k_tokens",
                        ),
                        file_search_per_gb_per_day: default("file_search_per_gb_per_day"),
                        file_search: default("file_search"),
                    },
                    file_search: case.get("file_search_call").map(|_| {
                        crate::assistant_tools::FileSearch {
                            requested: params["file_search"].is_object(),
                            storage: params["file_search"]["storage_gb"].as_f64().map(
                                |gigabytes| Storage {
                                    gigabytes,
                                    days: params["file_search"]["days"].as_f64().unwrap_or(0.0),
                                },
                            ),
                        }
                    }),
                }))
            }
            "session" => PriceQuery::Session(Box::new(crate::session::SessionQuery {
                header,
                voice: std::time::Duration::from_secs_f64(
                    case["voice_seconds"].as_f64().unwrap_or(0.0),
                ),
                audio: std::time::Duration::ZERO,
                text_messages: 0,
                characters: 0,
                translated: std::time::Duration::ZERO,
                transcribed: crate::session::TranscribedTokens::default(),
            })),
            "decisions" => PriceQuery::Decisions(Box::new(crate::query::TokensQuery {
                header,
                usage: crate::testing::usage(
                    case["usage"]["prompt_tokens"].as_u64().unwrap(),
                    case["usage"]["completion_tokens"].as_u64().unwrap(),
                ),
                requested_model: None,
            })),
            "vector_store_search" => PriceQuery::VectorStoreSearch(Box::new(
                crate::vector_store::VectorStoreSearchQuery { header },
            )),
            "a2a" => {
                let details = &case["model_call_details"];
                let params = &details["litellm_params"];
                PriceQuery::A2a(Box::new(A2aQuery {
                    header: stated(header, &details["response_cost"]),
                    cost_per_query: rate(&params["cost_per_query"]),
                    input_cost_per_token: rate(&params["input_cost_per_token"]),
                    output_cost_per_token: rate(&params["output_cost_per_token"]),
                    tokens: details.get("usage").map(|usage| A2aTokens {
                        prompt: usage["prompt_tokens"].as_u64().unwrap(),
                        completion: usage["completion_tokens"].as_u64().unwrap(),
                    }),
                }))
            }
            "mcp" => {
                let details = &case["model_call_details"];
                let call = &details["mcp_tool_call_metadata"];
                let info = &call["mcp_server_cost_info"];
                PriceQuery::Mcp(Box::new(McpQuery {
                    header: stated(header, &details["response_cost"]),
                    tool_name: call["name"].as_str().unwrap().into(),
                    tool_cost_per_query: info["tool_name_to_cost_per_query"]
                        .as_object()
                        .into_iter()
                        .flatten()
                        .filter_map(|(tool, cost)| Some((tool.as_str().into(), rate(cost)?)))
                        .collect(),
                    default_cost_per_query: rate(&info["default_cost_per_query"]),
                }))
            }
            other => panic!("no query for kind {other}"),
        }
    }

    fn priced(kind: &str, case: &Value) -> PriceOutcome {
        let (source, candidates) = match case["row_key"].as_str() {
            Some(key) => {
                let provider: Provider = case["provider"]
                    .as_str()
                    .unwrap_or("bedrock")
                    .parse()
                    .unwrap();
                (
                    TestSource::with_row(key, fixture_row(&case["row"])),
                    vec![candidate(provider, case["model"].as_str().unwrap_or(key))],
                )
            }
            None => (TestSource::default(), Vec::new()),
        };
        let source = case
            .get("extra_rows")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .fold(source, |source, (key, row)| {
                source.and_row(key, fixture_row(row))
            });
        let (source, header) = match case.get("deployment_row").filter(|row| row.is_object()) {
            Some(row) => (
                source.and_row("deployment", fixture_row(row)),
                Header {
                    source: crate::query::PriceSource::Row {
                        row: crate::testing::row_ref("deployment"),
                        breakdown_by_name: false,
                    },
                    ..header(candidates)
                },
            ),
            None => (source, header(candidates)),
        };
        price(&source, &query(kind, case, header))
    }

    #[rstest]
    #[case::ocr_mistral_pages("ocr", "mistral_pages")]
    #[case::ocr_mistral_pages_and_annotations("ocr", "mistral_pages_and_annotations")]
    #[case::ocr_mistral_annotations_only("ocr", "mistral_annotations_only")]
    #[case::ocr_azure_doc_intelligence_pages("ocr", "azure_doc_intelligence_pages")]
    #[case::ocr_annotation_borrows_page_rate(
        "ocr",
        "azure_doc_intelligence_annotation_borrows_page_rate"
    )]
    #[case::ocr_reducto_credits("ocr", "reducto_credits")]
    #[case::ocr_reducto_no_credits_reported("ocr", "reducto_no_credits_reported")]
    #[case::ocr_reducto_nothing_reported("ocr", "reducto_nothing_reported")]
    #[case::ocr_deployment_page_price_over_the_catalog(
        "ocr",
        "deployment_page_price_over_the_catalog"
    )]
    #[case::ocr_deployment_annotation_price_only("ocr", "deployment_annotation_price_only")]
    #[case::ocr_deployment_credit_price_on_a_page_row(
        "ocr",
        "deployment_credit_price_on_a_page_row"
    )]
    #[case::ocr_batch_listed_batch_page_price("ocr", "batch_listed_batch_page_price")]
    #[case::ocr_batch_borrows_the_online_price("ocr", "batch_borrows_the_online_price")]
    #[case::ocr_batch_deployment_online_price_over_a_catalog_batch_price(
        "ocr",
        "batch_deployment_online_price_over_a_catalog_batch_price"
    )]
    #[case::ocr_batch_no_pages("ocr", "batch_no_pages")]
    #[case::search_flat_one_query("search", "flat_one_query")]
    #[case::search_flat_three_queries("search", "flat_three_queries")]
    #[case::search_tiered_default_results("search", "tiered_default_results")]
    #[case::search_tiered_first_tier_top("search", "tiered_first_tier_top")]
    #[case::search_tiered_second_tier("search", "tiered_second_tier")]
    #[case::search_tiered_past_every_tier("search", "tiered_past_every_tier")]
    #[case::search_tiered_zero_results("search", "tiered_zero_results")]
    #[case::search_tavily_advanced_depth("search", "tavily_advanced_depth")]
    #[case::search_tavily_unpriced_depth("search", "tavily_unpriced_depth")]
    #[case::search_linkup_deep("search", "linkup_deep")]
    #[case::search_seltz_tier_is_trimmed_and_lowercased(
        "search",
        "seltz_tier_is_trimmed_and_lowercased"
    )]
    #[case::search_mode_on_a_named_model_is_ignored("search", "mode_on_a_named_model_is_ignored")]
    #[case::search_parallel_ai_basic("search", "parallel_ai_basic")]
    #[case::search_parallel_ai_fast_mode("search", "parallel_ai_fast_mode")]
    #[case::search_parallel_ai_turbo_mode("search", "parallel_ai_turbo_mode")]
    #[case::search_parallel_ai_pro_processor("search", "parallel_ai_pro_processor")]
    #[case::search_parallel_ai_max_results_past_the_included(
        "search",
        "parallel_ai_max_results_past_the_included"
    )]
    #[case::search_parallel_ai_usage_skus("search", "parallel_ai_usage_skus")]
    #[case::search_parallel_ai_usage_without_additional_results(
        "search",
        "parallel_ai_usage_without_additional_results"
    )]
    #[case::rerank_search_units("rerank", "search_units")]
    #[case::rerank_search_units_and_tokens("rerank", "search_units_and_tokens")]
    #[case::rerank_no_billed_units("rerank", "no_billed_units")]
    #[case::rerank_empty_billed_units("rerank", "empty_billed_units")]
    #[case::rerank_jina_ai_total_tokens("rerank", "jina_ai_total_tokens")]
    #[case::rerank_jina_ai_no_total_tokens("rerank", "jina_ai_no_total_tokens")]
    #[case::rerank_voyage_total_tokens("rerank", "voyage_total_tokens")]
    #[case::rerank_dashscope_total_tokens("rerank", "dashscope_total_tokens")]
    #[case::rerank_deepinfra_total_tokens("rerank", "deepinfra_total_tokens")]
    #[case::rerank_deepinfra_search_units_on_a_query_row(
        "rerank",
        "deepinfra_search_units_on_a_query_row"
    )]
    #[case::rerank_hosted_vllm_total_tokens("rerank", "hosted_vllm_total_tokens")]
    #[case::rerank_hosted_vllm_no_tokens_bills_search_units(
        "rerank",
        "hosted_vllm_no_tokens_bills_search_units"
    )]
    #[case::rerank_fireworks_ai_search_units_at_the_query_rate(
        "rerank",
        "fireworks_ai_search_units_at_the_query_rate"
    )]
    #[case::speech_characters("speech", "characters")]
    #[case::speech_no_characters("speech", "no_characters")]
    #[case::speech_text_tokens("speech", "text_tokens")]
    #[case::speech_audio_output_tokens("speech", "audio_output_tokens")]
    #[case::speech_vertex_ai_lyria_generation("speech", "vertex_ai_lyria_generation")]
    #[case::transcription_input_seconds("transcription", "input_seconds")]
    #[case::transcription_output_seconds("transcription", "output_seconds")]
    #[case::transcription_no_duration("transcription", "no_duration")]
    #[case::transcription_audio_and_text_tokens("transcription", "audio_and_text_tokens")]
    #[case::transcription_tokens_on_a_row_without_seconds(
        "transcription",
        "tokens_on_a_row_without_seconds"
    )]
    #[case::transcription_tokens_on_a_second_priced_row(
        "transcription",
        "tokens_on_a_second_priced_row"
    )]
    #[case::video_per_video_second("video", "per_video_second")]
    #[case::video_per_video_second_three_videos("video", "per_video_second_three_videos")]
    #[case::video_flat_per_video("video", "flat_per_video")]
    #[case::video_flat_per_video_two_videos("video", "flat_per_video_two_videos")]
    #[case::video_per_output_second("video", "per_output_second")]
    #[case::video_no_duration("video", "no_duration")]
    #[case::video_provider_reported_cost("video", "provider_reported_cost")]
    #[case::video_resolution_rate("video", "resolution_rate")]
    #[case::video_unlisted_resolution("video", "unlisted_resolution")]
    #[case::batch_openai_listed_batch_prices("batch", "openai_listed_batch_prices")]
    #[case::batch_openai_cached_prompt("batch", "openai_cached_prompt")]
    #[case::batch_anthropic_cache_reads_and_writes("batch", "anthropic_cache_reads_and_writes")]
    #[case::batch_derived_prices("batch", "derived_prices")]
    #[case::batch_set_batch_input_price("batch", "set_batch_input_price")]
    #[case::batch_no_cache_prices("batch", "no_cache_prices")]
    #[case::batch_own_batch_cache_prices("batch", "own_batch_cache_prices")]
    #[case::assistant_tools_storage_at_the_default("assistant_tools", "storage_at_the_default")]
    #[case::assistant_tools_storage_at_the_listed_price(
        "assistant_tools",
        "storage_at_the_listed_price"
    )]
    #[case::assistant_tools_computer_use_at_the_defaults(
        "assistant_tools",
        "computer_use_at_the_defaults"
    )]
    #[case::assistant_tools_computer_use_listed_input_only(
        "assistant_tools",
        "computer_use_listed_input_only"
    )]
    #[case::assistant_tools_sessions_at_the_listed_price(
        "assistant_tools",
        "sessions_at_the_listed_price"
    )]
    #[case::assistant_tools_sessions_at_the_container_price(
        "assistant_tools",
        "sessions_at_the_container_price"
    )]
    #[case::assistant_tools_every_add_on("assistant_tools", "every_add_on")]
    #[case::assistant_tools_another_provider("assistant_tools", "another_provider")]
    #[case::assistant_tools_file_search_openai_default(
        "assistant_tools",
        "file_search_openai_default"
    )]
    #[case::assistant_tools_file_search_listed_flat_price(
        "assistant_tools",
        "file_search_listed_flat_price"
    )]
    #[case::assistant_tools_file_search_azure_default_storage(
        "assistant_tools",
        "file_search_azure_default_storage"
    )]
    #[case::assistant_tools_file_search_azure_listed_storage(
        "assistant_tools",
        "file_search_azure_listed_storage"
    )]
    #[case::assistant_tools_file_search_azure_no_storage(
        "assistant_tools",
        "file_search_azure_no_storage"
    )]
    #[case::assistant_tools_file_search_azure_flat_price_without_a_storage_price(
        "assistant_tools",
        "file_search_azure_flat_price_without_a_storage_price"
    )]
    #[case::assistant_tools_file_search_not_requested(
        "assistant_tools",
        "file_search_not_requested"
    )]
    #[case::image_aiml_returned_images("image", "aiml_returned_images")]
    #[case::image_aiml_no_images("image", "aiml_no_images")]
    #[case::image_recraft_returned_images("image", "recraft_returned_images")]
    #[case::image_dashscope_returned_images("image", "dashscope_returned_images")]
    #[case::image_dashscope_input_images_without_a_price(
        "image",
        "dashscope_input_images_without_a_price"
    )]
    #[case::image_dashscope_billed_input_images("image", "dashscope_billed_input_images")]
    #[case::image_bedrock_titan_returned_images("image", "bedrock_titan_returned_images")]
    #[case::image_bedrock_stability_3_returned_images(
        "image",
        "bedrock_stability_3_returned_images"
    )]
    #[case::image_bedrock_stable_image_no_images("image", "bedrock_stable_image_no_images")]
    #[case::image_bedrock_stability_1_default_size_and_steps(
        "image",
        "bedrock_stability_1_default_size_and_steps"
    )]
    #[case::image_bedrock_stability_1_max_steps("image", "bedrock_stability_1_max_steps")]
    #[case::image_bedrock_stability_1_sized_row("image", "bedrock_stability_1_sized_row")]
    #[case::chat_openai_cached_prompt("chat", "openai_cached_prompt")]
    #[case::chat_openai_plain("chat", "openai_plain")]
    #[case::chat_azure_cached_prompt("chat", "azure_cached_prompt")]
    #[case::chat_dashscope_cached_prompt("chat", "dashscope_cached_prompt")]
    #[case::chat_dashscope_audio_bills_as_text("chat", "dashscope_audio_bills_as_text")]
    #[case::chat_gemini_cached_prompt("chat", "gemini_cached_prompt")]
    #[case::chat_gemini_plain("chat", "gemini_plain")]
    #[case::chat_groq_plain("chat", "groq_plain")]
    #[case::chat_groq_cached_prompt("chat", "groq_cached_prompt")]
    #[case::chat_lemonade_is_free("chat", "lemonade_is_free")]
    #[case::chat_perplexity_plain("chat", "perplexity_plain")]
    #[case::chat_perplexity_cached_prompt("chat", "perplexity_cached_prompt")]
    #[case::chat_perplexity_searches("chat", "perplexity_searches")]
    #[case::chat_perplexity_deep_research("chat", "perplexity_deep_research")]
    #[case::chat_perplexity_reasoning_without_its_own_price(
        "chat",
        "perplexity_reasoning_without_its_own_price"
    )]
    #[case::chat_perplexity_ignores_prompt_bands("chat", "perplexity_ignores_prompt_bands")]
    #[case::chat_deepseek_plain("chat", "deepseek_plain")]
    #[case::chat_deepseek_cached_prompt("chat", "deepseek_cached_prompt")]
    #[case::chat_tencent_cached_prompt("chat", "tencent_cached_prompt")]
    #[case::chat_amazon_nova_cached_prompt("chat", "amazon_nova_cached_prompt")]
    #[case::chat_databricks_cache_reads_and_writes("chat", "databricks_cache_reads_and_writes")]
    #[case::chat_xai_reasoning_inside_completion("chat", "xai_reasoning_inside_completion")]
    #[case::chat_xai_reasoning_beside_completion("chat", "xai_reasoning_beside_completion")]
    #[case::chat_xai_ignores_a_reasoning_price("chat", "xai_ignores_a_reasoning_price")]
    #[case::image_tencent_unitemized_output_is_image_tokens(
        "image",
        "tencent_unitemized_output_is_image_tokens"
    )]
    #[case::image_tencent_itemized_output("image", "tencent_itemized_output")]
    #[case::image_tencent_unitemized_output_without_images_is_text(
        "image",
        "tencent_unitemized_output_without_images_is_text"
    )]
    #[case::image_tencent_no_usage_bills_each_image("image", "tencent_no_usage_bills_each_image")]
    #[case::image_tencent_usage_on_a_row_without_token_prices_is_free(
        "image",
        "tencent_usage_on_a_row_without_token_prices_is_free"
    )]
    #[case::image_tencent_zero_usage_bills_each_image(
        "image",
        "tencent_zero_usage_bills_each_image"
    )]
    #[case::image_runwayml_720p_ratio("image", "runwayml_720p_ratio")]
    #[case::image_runwayml_1080p_ratio("image", "runwayml_1080p_ratio")]
    #[case::image_runwayml_square_size("image", "runwayml_square_size")]
    #[case::image_runwayml_unknown_size("image", "runwayml_unknown_size")]
    #[case::image_runwayml_unreadable_ratio("image", "runwayml_unreadable_ratio")]
    #[case::image_runwayml_no_ratio("image", "runwayml_no_ratio")]
    #[case::image_runwayml_row_without_tiers("image", "runwayml_row_without_tiers")]
    #[case::image_volcengine_1k_and_2k_images("image", "volcengine_1k_and_2k_images")]
    #[case::image_volcengine_4k_falls_back_to_2k("image", "volcengine_4k_falls_back_to_2k")]
    #[case::image_volcengine_4k_entry_price("image", "volcengine_4k_entry_price")]
    #[case::image_volcengine_no_size("image", "volcengine_no_size")]
    #[case::image_volcengine_layers("image", "volcengine_layers")]
    #[case::image_volcengine_layers_without_layer_prices(
        "image",
        "volcengine_layers_without_layer_prices"
    )]
    #[case::image_volcengine_input_images_beyond_the_free_one(
        "image",
        "volcengine_input_images_beyond_the_free_one"
    )]
    #[case::image_volcengine_only_the_free_input_image(
        "image",
        "volcengine_only_the_free_input_image"
    )]
    #[case::image_volcengine_input_images_without_free_ones(
        "image",
        "volcengine_input_images_without_free_ones"
    )]
    #[case::image_volcengine_row_without_tiers("image", "volcengine_row_without_tiers")]
    #[case::image_xai_default_quality_and_resolution("image", "xai_default_quality_and_resolution")]
    #[case::image_xai_low_quality_2k("image", "xai_low_quality_2k")]
    #[case::image_xai_low_quality_edit("image", "xai_low_quality_edit")]
    #[case::image_fal_ai_resolution_as_written("image", "fal_ai_resolution_as_written")]
    #[case::image_fal_ai_resolution_in_lower_case("image", "fal_ai_resolution_in_lower_case")]
    #[case::image_fal_ai_fractional_resolution("image", "fal_ai_fractional_resolution")]
    #[case::image_fal_ai_resolution_without_reported_units(
        "image",
        "fal_ai_resolution_without_reported_units"
    )]
    #[case::image_gemini_unitemized_output_is_image_tokens(
        "image",
        "gemini_unitemized_output_is_image_tokens"
    )]
    #[case::image_gemini_itemized_output("image", "gemini_itemized_output")]
    #[case::image_gemini_no_usage_bills_each_image("image", "gemini_no_usage_bills_each_image")]
    #[case::image_vertex_ai_unitemized_output_is_image_tokens(
        "image",
        "vertex_ai_unitemized_output_is_image_tokens"
    )]
    #[case::image_vertex_ai_itemized_output("image", "vertex_ai_itemized_output")]
    #[case::image_azure_ai_unitemized_output_is_image_tokens(
        "image",
        "azure_ai_unitemized_output_is_image_tokens"
    )]
    #[case::image_azure_ai_itemized_output("image", "azure_ai_itemized_output")]
    #[case::image_azure_ai_flat_price_bills_requested_images(
        "image",
        "azure_ai_flat_price_bills_requested_images"
    )]
    #[case::image_azure_ai_flat_price_bills_returned_images(
        "image",
        "azure_ai_flat_price_bills_returned_images"
    )]
    #[case::image_azure_ai_token_row_without_usage_is_free(
        "image",
        "azure_ai_token_row_without_usage_is_free"
    )]
    #[case::image_openai_gpt_image_unitemized_output("image", "openai_gpt_image_unitemized_output")]
    #[case::image_openai_gpt_image_itemized_output("image", "openai_gpt_image_itemized_output")]
    #[case::image_openai_gpt_image_without_usage_is_free(
        "image",
        "openai_gpt_image_without_usage_is_free"
    )]
    #[case::image_azure_gpt_image_itemized_output("image", "azure_gpt_image_itemized_output")]
    #[case::session_closed_live_voice_session("session", "closed_live_voice_session")]
    #[case::session_reported_seconds_of_an_open_session(
        "session",
        "reported_seconds_of_an_open_session"
    )]
    #[case::session_no_live_events("session", "no_live_events")]
    #[case::decisions_rates_replace_online("decisions", "decisions_rates_replace_online")]
    #[case::decisions_request_only("decisions", "request_only")]
    #[case::decisions_request_price_over_token_rates("decisions", "request_price_over_token_rates")]
    #[case::decisions_token_rates_over_online_request_price(
        "decisions",
        "token_rates_over_online_request_price"
    )]
    #[case::video_clip("video", "clip")]
    #[case::video_clip_two_videos("video", "clip_two_videos")]
    #[case::video_clip_length_rounds_to_even("video", "clip_length_rounds_to_even")]
    #[case::video_unlisted_clip_length("video", "unlisted_clip_length")]
    #[case::video_unlisted_clip_resolution("video", "unlisted_clip_resolution")]
    #[case::image_pixels_default_size("image", "pixels_default_size")]
    #[case::image_pixels_two_images("image", "pixels_two_images")]
    #[case::image_output_image("image", "output_image")]
    #[case::image_output_image_four("image", "output_image_four")]
    #[case::guardrail_one_unit("guardrail", "one_unit")]
    #[case::guardrail_every_unit("guardrail", "every_unit")]
    #[case::guardrail_unpriced_unit("guardrail", "unpriced_unit")]
    #[case::guardrail_no_usage("guardrail", "no_usage")]
    #[case::vector_store_vertex_search_api("vector_store_search", "vertex_search_api")]
    #[case::vector_store_vertex_rag_api("vector_store_search", "vertex_rag_api")]
    #[case::vector_store_unpriced_provider("vector_store_search", "unpriced_provider")]
    #[case::a2a_nothing_configured("a2a", "nothing_configured")]
    #[case::a2a_cost_per_query("a2a", "cost_per_query")]
    #[case::a2a_response_cost_wins("a2a", "response_cost_wins")]
    #[case::a2a_token_rates("a2a", "token_rates")]
    #[case::a2a_token_rates_without_usage("a2a", "token_rates_without_usage")]
    #[case::mcp_tool_price("mcp", "tool_price")]
    #[case::mcp_default_price("mcp", "default_price")]
    #[case::mcp_no_cost_info("mcp", "no_cost_info")]
    #[case::mcp_response_cost_wins("mcp", "response_cost_wins")]
    fn rust_bills_what_python_billed(#[case] kind: &str, #[case] name: &str) {
        let case = case(kind, name);
        let PriceOutcome::Priced(receipt) = priced(kind, &case) else {
            panic!("{kind} {name} did not price");
        };
        assert_eq!(receipt.total, case["expected"]["total"].as_f64().unwrap());
    }

    #[rstest]
    #[case::ocr_mistral_no_pages("ocr", "mistral_no_pages")]
    fn rust_does_not_price_what_python_raised_on(#[case] kind: &str, #[case] name: &str) {
        let case = case(kind, name);
        assert!(case["expected"]["raises"].is_string());
        assert!(matches!(priced(kind, &case), PriceOutcome::Unpriced(_)));
    }
}
