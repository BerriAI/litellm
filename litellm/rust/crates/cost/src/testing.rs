use std::collections::BTreeMap;

use crate::adjust::{Discounts, MarginRule, Margins};
use crate::call::CallContext;
use crate::money::UnitPrice;
use crate::price::{
    Adjustments, Band, Billing, CacheTtl, InputUnit, Meter, OffPeak, OffPeakRates, OutputUnit,
    Price, Prices, ServiceTier, TokenKind, When,
};
use crate::query::{
    AdjustmentPolicy, Basis, Candidate, Header, Modalities, PriceSource, Provider, TokenUsage,
    TokensQuery,
};
use crate::row::{LoweredRow, Provenance, RowFacts, RowPrices, RowRef, RowSource};
use crate::schedule::{Schedule, Window};

pub(crate) const BASE: Band = Band::Base;
pub(crate) const AUDIO_INPUT: Meter = Meter::Input(InputUnit::Token(TokenKind::Audio));
pub(crate) const IMAGE_OUTPUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Image));
pub(crate) const CACHE_WRITE_HOUR: Meter = Meter::CacheWrite {
    kind: TokenKind::Text,
    ttl: CacheTtl::OneHour,
};

pub(crate) fn over(tokens: u64) -> Band {
    Band::over_prompt_tokens(tokens)
}

pub(crate) fn prices(rates: &[(Meter, ServiceTier, Band, f64)]) -> Prices {
    prices_with(rates, None, Billing::default())
}

pub(crate) fn prices_with(
    rates: &[(Meter, ServiceTier, Band, f64)],
    off_peak: Option<OffPeak>,
    billing: Billing,
) -> Prices {
    Prices::new(
        rates
            .iter()
            .map(|(meter, tier, band, rate)| {
                (
                    Price::online(
                        meter.clone(),
                        When {
                            tier: *tier,
                            band: *band,
                        },
                    ),
                    UnitPrice::new(*rate).unwrap(),
                )
            })
            .collect(),
        off_peak,
        billing,
    )
}

pub(crate) fn off_peak_all_day(rates: OffPeakRates) -> Option<OffPeak> {
    OffPeak::new(
        Schedule {
            windows: vec![Window {
                hours: vec!["00:00-00:00".parse().unwrap()],
                weekdays: None,
            }],
            weekday_timezone: None,
        },
        rates,
    )
}

pub(crate) fn call() -> CallContext {
    tier_call(ServiceTier::Standard)
}

pub(crate) fn tier_call(tier: ServiceTier) -> CallContext {
    CallContext {
        tier,
        channel: crate::price::Channel::Online,
        residency: None,
        fedramp_endpoint: false,
        non_global_endpoint: false,
        speed: None,
        inference_geo: None,
        completion_window: None,
        at: "2026-08-26T07:00:00Z".parse().unwrap(),
        overlay: None,
    }
}

pub(crate) fn quote_rate(
    prices: &Prices,
    call: &CallContext,
    prompt_tokens: u64,
    meter: &Meter,
) -> Option<(f64, Option<Meter>)> {
    prices
        .quote(call, prompt_tokens)
        .rate(meter)
        .map(|rate| (rate.unit_price.get(), rate.fallback_from))
}

pub(crate) fn basis() -> Basis {
    Basis {
        service_tier: ServiceTier::Standard,
        data_residency: None,
        vertex_location: None,
        completion_window: None,
        at: call().at,
    }
}

/// One lowered row for `TestSource`. `tiers` makes it a `tiered_pricing` row over `prices`
#[derive(Clone, Debug, Default)]
pub(crate) struct TestRow {
    pub prices: Prices,
    pub tiers: Option<Prices>,
    pub adjustments: Adjustments,
    pub facts: RowFacts,
}

impl LoweredRow for TestRow {
    fn prices(&self) -> RowPrices<'_> {
        match &self.tiers {
            Some(tiers) => RowPrices::Tiered {
                tiers,
                empty_prompt: &self.prices,
            },
            None => RowPrices::Flat(&self.prices),
        }
    }

    fn adjustments(&self) -> &Adjustments {
        &self.adjustments
    }

    fn facts(&self) -> &RowFacts {
        &self.facts
    }
}

/// Rows keyed by the model name that resolves to them, plus the discount and margin config
#[derive(Clone, Debug, Default)]
pub(crate) struct TestSource {
    rows: BTreeMap<String, (RowRef, TestRow)>,
    discounts: Discounts,
    margins: Margins,
}

impl TestSource {
    pub(crate) fn with_row(model: &str, row: TestRow) -> Self {
        Self::default().and_row(model, row)
    }

    pub(crate) fn and_row(self, model: &str, row: TestRow) -> Self {
        let rows = self
            .rows
            .into_iter()
            .chain([(model.to_owned(), (row_ref(model), row))])
            .collect();
        Self { rows, ..self }
    }

    pub(crate) fn with_provenance(self, model: &str, provenance: Provenance) -> Self {
        let rows = self
            .rows
            .into_iter()
            .map(|(name, (at, row))| {
                let at = if name == model {
                    RowRef { provenance, ..at }
                } else {
                    at
                };
                (name, (at, row))
            })
            .collect();
        Self { rows, ..self }
    }

    pub(crate) fn with_discounts(self, rules: &[(&str, f64)]) -> Self {
        Self {
            discounts: Discounts::new(
                rules
                    .iter()
                    .map(|(key, fraction)| ((*key).to_owned(), *fraction)),
            ),
            ..self
        }
    }

    pub(crate) fn with_margins(self, rules: Vec<(String, MarginRule)>) -> Self {
        Self {
            margins: Margins::new(rules),
            ..self
        }
    }
}

impl RowSource for TestSource {
    type Row = TestRow;

    fn resolve(&self, candidate: &Candidate) -> Option<RowRef> {
        self.rows.get(&*candidate.model).map(|(at, _)| at.clone())
    }

    fn row(&self, at: &RowRef) -> Option<&TestRow> {
        self.rows
            .values()
            .find(|(key, _)| key.key == at.key)
            .map(|(_, row)| row)
    }

    fn discounts(&self) -> &Discounts {
        &self.discounts
    }

    fn margins(&self) -> &Margins {
        &self.margins
    }
}

pub(crate) fn row_ref(key: &str) -> RowRef {
    RowRef {
        key: key.into(),
        provenance: Provenance::Catalog,
    }
}

pub(crate) fn candidate(provider: Provider, model: &str) -> Candidate {
    Candidate {
        model: model.into(),
        provider,
    }
}

/// A row with a standard text input and output rate
pub(crate) fn text_row(input: f64, output: f64) -> TestRow {
    TestRow {
        prices: prices(&[
            (Meter::TEXT_INPUT, ServiceTier::Standard, BASE, input),
            (Meter::TEXT_OUTPUT, ServiceTier::Standard, BASE, output),
        ]),
        ..TestRow::default()
    }
}

/// Uncached text input and text output, the prompt being the input
pub(crate) fn usage(input: u64, output: u64) -> TokenUsage {
    TokenUsage {
        prompt_tokens: input,
        input: Modalities {
            text: input,
            ..Modalities::default()
        },
        output: Modalities {
            text: output,
            ..Modalities::default()
        },
        ..TokenUsage::default()
    }
}

/// A row captured in a parity fixture, lowered by hand for the handful of keys the fixtures hold
pub(crate) fn fixture_row(row: &serde_json::Value) -> TestRow {
    let fields = row.as_object().expect("a fixture row is an object");
    let rate = |key: &str| fields.get(key).and_then(serde_json::Value::as_f64);
    let listed: Vec<(Meter, ServiceTier, Band, f64)> = fields
        .iter()
        .filter_map(|(key, value)| Some((fixture_price(key)?, value.as_f64()?)))
        .map(|((meter, tier, band), rate)| (meter, tier, band, rate))
        .collect();
    let result_tiers = |tier: &serde_json::Value| {
        let from = tier.get("max_results_range")?.get(0)?.as_u64()?;
        Some((
            Meter::Input(InputUnit::Query {
                over_results: std::num::NonZeroU64::new(from.saturating_sub(1)),
            }),
            ServiceTier::Standard,
            BASE,
            tier["input_cost_per_query"].as_f64()?,
        ))
    };
    let written_tiers = fields
        .get("tiered_pricing")
        .and_then(serde_json::Value::as_array);
    let guardrail_units = fields
        .get("guardrail_cost_per_unit")
        .and_then(serde_json::Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(unit, rate)| {
            Some((
                Meter::Guardrail(crate::price::GuardrailUnit::new(unit)),
                ServiceTier::Standard,
                BASE,
                rate.as_f64()?,
            ))
        });
    let clips =
        fields
            .get("output_cost_per_video_clip")
            .and_then(serde_json::Value::as_object)
            .into_iter()
            .flatten()
            .flat_map(|(length, by_resolution)| {
                let seconds: u64 = length.trim_end_matches('s').parse().unwrap();
                by_resolution.as_object().into_iter().flatten().filter_map(
                    move |(resolution, rate)| {
                        Some((
                            Meter::Output(OutputUnit::VideoClip {
                                seconds,
                                resolution: crate::price::Resolution::new(resolution)?,
                            }),
                            ServiceTier::Standard,
                            BASE,
                            rate.as_f64()?,
                        ))
                    },
                )
            });
    let image_tiers = fields.iter().filter_map(|(key, rate)| {
        let size = crate::price::ImageSize::new(key.strip_prefix("output_cost_per_image_")?)?;
        Some((
            Meter::Output(OutputUnit::Image(Some(size))),
            ServiceTier::Standard,
            BASE,
            rate.as_f64()?,
        ))
    });
    let nested = |provider: &'static str| {
        fields
            .get("provider_specific_entry")
            .and_then(|entry| entry.get(provider)?.as_object())
            .into_iter()
            .flatten()
    };
    let runwayml_tiers = nested("runwayml_image").filter_map(|(key, rate)| {
        let tier = crate::price::Resolution::new(key.strip_prefix("output_cost_per_image_")?)?;
        Some((
            Meter::Output(OutputUnit::ImageAt(tier)),
            ServiceTier::Standard,
            BASE,
            rate.as_f64()?,
        ))
    });
    let volcengine_tiers = nested("volcengine_image").filter_map(|(key, rate)| {
        let (layer, size) = match key.strip_prefix("layer_output_cost_per_image_") {
            Some(size) => (true, size),
            None => (false, key.strip_prefix("output_cost_per_image_")?),
        };
        let size = crate::price::ImageSize::new(size)?;
        Some((
            Meter::Output(OutputUnit::EntryImage { size, layer }),
            ServiceTier::Standard,
            BASE,
            rate.as_f64()?,
        ))
    });
    let free_input_images = nested("volcengine_image")
        .find_map(|(key, count)| (key == "free_input_images").then(|| count.as_u64())?)
        .unwrap_or(0);
    let listed: Vec<(Meter, ServiceTier, Band, f64)> = listed
        .into_iter()
        .chain(clips)
        .chain(image_tiers)
        .chain(runwayml_tiers)
        .chain(volcengine_tiers)
        .chain(written_tiers.into_iter().flatten().filter_map(result_tiers))
        .chain(guardrail_units)
        .chain(
            fields
                .get("search_context_cost_per_query")
                .and_then(serde_json::Value::as_object)
                .into_iter()
                .flatten()
                .filter_map(|(key, value)| {
                    let (meter, tier, band) = fixture_price(key)?;
                    Some((meter, tier, band, value.as_f64()?))
                }),
        )
        .collect();
    let tiers = written_tiers
        .filter(|tiers| tiers.iter().all(|tier| tier.get("range").is_some()))
        .map(|tiers| {
            let bands = std::iter::once(BASE).chain(
                tiers
                    .iter()
                    .map(|tier| over(tier["range"][1].as_f64().unwrap() as u64)),
            );
            let tiered: Vec<(Meter, ServiceTier, Band, f64)> = tiers
                .iter()
                .zip(bands)
                .flat_map(|(tier, band)| {
                    [Meter::TEXT_INPUT, Meter::TEXT_OUTPUT]
                        .into_iter()
                        .zip(["input_cost_per_token", "output_cost_per_token"])
                        .filter_map(move |(meter, key)| {
                            Some((meter, ServiceTier::Standard, band, tier[key].as_f64()?))
                        })
                })
                .collect();
            prices(&tiered)
        });
    let entry = fields
        .get("provider_specific_entry")
        .and_then(serde_json::Value::as_object);
    let uplift = |key: &str, uplift: crate::price::Uplift| {
        let factor = entry?.get(key)?.as_f64()?;
        Some((uplift, crate::money::Multiplier::new(factor)?))
    };
    let decisions: Vec<(Meter, f64)> = fields
        .iter()
        .filter_map(|(key, value)| {
            let (meter, _, _) = fixture_price(key.strip_suffix("_decisions")?)?;
            Some((meter, value.as_f64()?))
        })
        .collect();
    let batches: Vec<(Meter, f64)> = fields
        .iter()
        .filter_map(|(key, value)| {
            let (meter, _, _) = fixture_price(key.strip_suffix("_batches")?)?;
            Some((meter, value.as_f64()?))
        })
        .collect();
    TestRow {
        prices: channel_over(
            channel_over(
                prices(&listed),
                crate::price::Channel::Decisions,
                &decisions,
            ),
            crate::price::Channel::Batch,
            &batches,
        ),
        tiers,
        adjustments: Adjustments::new(
            [
                uplift(
                    "us",
                    crate::price::Uplift::InferenceGeo(crate::call::InferenceGeo::new("us")),
                ),
                uplift(
                    "fast",
                    crate::price::Uplift::Speed(crate::call::Speed::Fast),
                ),
                rate("regional_endpoint_uplift_multiplier")
                    .and_then(crate::money::Multiplier::new)
                    .map(|factor| (crate::price::Uplift::NonGlobalEndpoint, factor)),
            ]
            .into_iter()
            .flatten(),
        ),
        facts: RowFacts {
            mode: match fields.get("mode").and_then(serde_json::Value::as_str) {
                Some("image_generation") => crate::row::RowMode::ImageGeneration,
                Some("image_edit") => crate::row::RowMode::ImageEdit,
                _ => crate::row::RowMode::Chat,
            },
            max_input_tokens: rate("max_input_tokens").map(|tokens| tokens as u64),
            max_output_tokens: rate("max_output_tokens").map(|tokens| tokens as u64),
            free_input_images,
            ..RowFacts::default()
        },
    }
}

fn fixture_price(key: &str) -> Option<(Meter, ServiceTier, Band)> {
    let (key, tier) = key
        .strip_suffix("_priority")
        .map_or((key, ServiceTier::Standard), |key| {
            (key, ServiceTier::Priority)
        });
    let (key, band) = [
        ("_above_200k_tokens", 200_000),
        ("_above_100k_tokens", 100_000),
    ]
    .into_iter()
    .find_map(|(suffix, floor)| Some((key.strip_suffix(suffix)?, over(floor))))
    .unwrap_or((key, BASE));
    if let Some(resolution) = key.strip_prefix("output_cost_per_second_") {
        let meter = Meter::Output(OutputUnit::Second(crate::price::Resolution::new(
            resolution,
        )));
        return Some((meter, tier, band));
    }
    let meter = match key {
        "ocr_cost_per_page" => Meter::Feature(crate::price::Feature::OcrPage),
        "ocr_cost_per_credit" => Meter::Feature(crate::price::Feature::OcrCredit),
        "annotation_cost_per_page" => Meter::Feature(crate::price::Feature::AnnotationPage),
        "vector_store_cost_per_gb_per_day" => {
            Meter::Feature(crate::price::Feature::VectorStoreGbDay)
        }
        "computer_use_input_cost_per_1k_tokens" => {
            Meter::Feature(crate::price::Feature::ComputerUseInputKiloToken)
        }
        "file_search_cost_per_1k_calls" => Meter::Feature(crate::price::Feature::FileSearch),
        "file_search_cost_per_gb_per_day" => Meter::Feature(crate::price::Feature::FileSearchGbDay),
        "code_interpreter_cost_per_session" => {
            Meter::Feature(crate::price::Feature::CodeInterpreterSession)
        }
        "input_cost_per_query" => Meter::Input(InputUnit::Query { over_results: None }),
        "input_cost_per_character" => Meter::Input(InputUnit::Character),
        "input_cost_per_second" => Meter::Input(InputUnit::Second),
        "output_cost_per_second" => Meter::Output(OutputUnit::Second(None)),
        "output_cost_per_video" => Meter::Output(OutputUnit::Video),
        "output_cost_per_video_per_second" => Meter::Output(OutputUnit::VideoSecond),
        "input_cost_per_pixel" => Meter::Input(InputUnit::Pixel),
        "input_cost_per_token" => Meter::TEXT_INPUT,
        "output_cost_per_token" => Meter::TEXT_OUTPUT,
        "output_cost_per_reasoning_token" => Meter::REASONING,
        "cache_read_input_token_cost" => Meter::CACHE_READ,
        "output_cost_per_audio_token" => {
            Meter::Output(OutputUnit::Token(crate::price::TokenKind::Audio))
        }
        "input_cost_per_audio_token" => {
            Meter::Input(InputUnit::Token(crate::price::TokenKind::Audio))
        }
        "input_cost_per_image_token" => Meter::Input(crate::price::InputUnit::Token(
            crate::price::TokenKind::Image,
        )),
        "output_cost_per_image_token" => {
            Meter::Output(OutputUnit::Token(crate::price::TokenKind::Image))
        }
        "cache_creation_input_token_cost" => Meter::CACHE_WRITE,
        "cache_creation_input_token_cost_above_1hr" => CACHE_WRITE_HOUR,
        "input_cost_per_image" => Meter::Input(InputUnit::Image),
        "output_cost_per_image" => Meter::Output(OutputUnit::Image(None)),
        "citation_cost_per_token" => Meter::Feature(crate::price::Feature::CitationToken),
        "search_context_size_low" => Meter::WebSearch(crate::price::SearchContextSize::Low),
        "search_context_size_medium" => Meter::WebSearch(crate::price::SearchContextSize::Medium),
        "search_context_size_high" => Meter::WebSearch(crate::price::SearchContextSize::High),
        _ => return None,
    };
    Some((meter, tier, band))
}

/// A catalog-priced token query for one candidate, with discount and margin keyed on its provider
pub(crate) fn tokens_query(provider: Provider, model: &str, usage: TokenUsage) -> TokensQuery {
    TokensQuery {
        header: Header {
            adjustments: AdjustmentPolicy::Apply {
                provider: Some(provider.to_string().into()),
                model: None,
                region: None,
            },
            candidates: vec![candidate(provider, model)],
            source: PriceSource::Catalog,
            basis: basis(),
            reported: None,
        },
        usage,
        requested_model: None,
        model_router_fee: None,
    }
}

/// A catalog-priced header over `candidates` with no adjustments
pub(crate) fn header(candidates: Vec<Candidate>) -> crate::query::Header {
    crate::query::Header {
        candidates,
        source: crate::query::PriceSource::Catalog,
        basis: basis(),
        adjustments: crate::query::AdjustmentPolicy::None,
        reported: None,
    }
}

/// A row with these standard base rates and nothing else
pub(crate) fn unit_row(rates: &[(Meter, f64)]) -> TestRow {
    let rates: Vec<_> = rates
        .iter()
        .map(|(meter, rate)| (meter.clone(), ServiceTier::Standard, BASE, *rate))
        .collect();
    TestRow {
        prices: prices(&rates),
        ..TestRow::default()
    }
}

/// The total of a priced outcome
pub(crate) fn total_of(outcome: crate::receipt::PriceOutcome) -> f64 {
    match outcome {
        crate::receipt::PriceOutcome::Priced(receipt) => receipt.total,
        crate::receipt::PriceOutcome::Unpriced(why) => {
            panic!("expected a priced call, got {why:?}")
        }
    }
}

/// `prices` with another channel's prices at the standard tier and base band laid beside the online ones
pub(crate) fn channel_over(
    prices: Prices,
    channel: crate::price::Channel,
    listed: &[(Meter, f64)],
) -> Prices {
    Prices::new(
        prices
            .iter()
            .map(|(price, rate)| (price.clone(), rate))
            .chain(listed.iter().map(|(meter, rate)| {
                (
                    Price {
                        meter: meter.clone(),
                        channel,
                        when: When::default(),
                    },
                    UnitPrice::new(*rate).unwrap(),
                )
            }))
            .collect(),
        None,
        prices.billing(),
    )
}
