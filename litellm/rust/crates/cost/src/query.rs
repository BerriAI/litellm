//! The typed query `price` answers. Hosts never build one: `candidates::price_call` walks the candidates for a `Call`
//! and builds it. Every kind shares one `Header` (the candidates to price, where the prices come from, the call facts
//! that pick a rate, and whether discount and margin apply), and `CallKind` names the pricing rule and holds what the
//! host reported for it. Python-shaped interpretation (candidate order, the served tier, reported-cost precedence) happens
//! before a query is built, never here

use std::time::Duration;

pub use litellm_token_usage::{CacheReads, CacheWrites, Modalities, TokenUsage, WebSearchUse};

use crate::money::UnitPrice;
use crate::price::{
    CacheReadMode, CacheTtl, Channel, InputUnit, Meter, OutputUnit, Residency, ServiceTier,
    TokenKind,
};
use crate::priced::Quantity;
use crate::row::RowRef;
use crate::usage::Usage;

/// One call to price: what every kind shares, and the call's kind with what its pricing rule reads
#[derive(Clone, Debug, PartialEq)]
pub struct PriceQuery {
    pub header: Header,
    pub kind: CallKind,
}

/// The kind of call, which names the pricing rule, with what the host reported and only the facts that rule reads. It
/// is tagged by the call, not by what the call measured, since one call can bill several meters. `Kind` is derived
/// from it rather than listed beside it, so a kind exists only once something prices it
#[derive(Clone, Debug, PartialEq, strum::EnumDiscriminants)]
#[strum_discriminants(name(Kind), derive(Hash))]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(tag = "kind", rename_all = "snake_case")
)]
pub enum CallKind {
    /// A chat, Messages or Responses call billed by its tokens
    Tokens {
        /// The model the client asked for, which decides the Azure AI Model Router fee
        #[cfg_attr(feature = "serde", serde(default))]
        requested_model: Option<Box<str>>,
        usage: TokenUsage,
    },
    /// An OCR call billed by the pages it processed and annotated, or by the credits its provider charged
    Ocr {
        /// `usage_info.pages_processed`, `None` when the response reported none
        #[cfg_attr(feature = "serde", serde(default))]
        pages: Option<u64>,
        /// `usage_info.pages_processed_annotation`
        #[cfg_attr(feature = "serde", serde(default))]
        annotation_pages: u64,
        /// `usage_info.credits`, `None` when the response reported none
        #[cfg_attr(feature = "serde", serde(default))]
        credits: Option<f64>,
        /// `Batch` for a line of a batch output file
        #[cfg_attr(feature = "serde", serde(default))]
        channel: Channel,
    },
}

/// What every kind carries
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct Header {
    /// Model names to price under, in the order Python tries them
    pub candidates: Vec<Candidate>,
    pub source: PriceSource,
    pub basis: Basis,
    pub adjustments: AdjustmentPolicy,
    /// A cost the provider or a hook stated for the call
    #[cfg_attr(feature = "serde", serde(default))]
    pub reported: Option<ReportedCost>,
}

/// A model name and the provider whose rules price it
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct Candidate {
    pub model: Box<str>,
    pub provider: Provider,
}

/// The provider whose pricing rules apply, `custom_llm_provider` as Python passes it to `cost_per_token`
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, strum::EnumString, strum::Display)]
#[cfg_attr(feature = "serde", derive(serde_with::DeserializeFromStr))]
pub enum Provider {
    #[strum(serialize = "anthropic")]
    Anthropic,
    #[strum(serialize = "bedrock")]
    Bedrock,
    #[strum(serialize = "bedrock_mantle")]
    BedrockMantle,
    #[strum(serialize = "vertex_ai")]
    VertexAi,
    #[strum(serialize = "azure_ai")]
    AzureAi,
    #[strum(default, transparent)]
    Other(String),
}

/// Where the rates come from
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(tag = "from", rename_all = "snake_case")
)]
pub enum PriceSource {
    /// The first candidate the catalog has a row for
    Catalog,
    /// One row the caller resolved, priced under the first candidate's provider. `breakdown_by_name` is set for
    /// `requested_model_info_override`, whose stored breakdown Python reads off the row the candidate names instead
    Row {
        row: RowRef,
        #[cfg_attr(feature = "serde", serde(default))]
        breakdown_by_name: bool,
    },
    /// `custom_cost_per_token`. A missing cache rate is the input rate
    FlatPerToken(FlatRates),
    /// `custom_cost_per_second`
    PerSecond { rate: UnitPrice },
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct FlatRates {
    pub input: UnitPrice,
    pub output: UnitPrice,
    #[cfg_attr(feature = "serde", serde(default))]
    pub cache_read: Option<UnitPrice>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub cache_write: Option<UnitPrice>,
}

/// The call facts that pick a rate, echoed on the receipt
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct Basis {
    #[cfg_attr(feature = "serde", serde(default))]
    pub service_tier: ServiceTier,
    #[cfg_attr(feature = "serde", serde(default))]
    pub data_residency: Option<DataResidency>,
    /// The Vertex AI location that served the call
    #[cfg_attr(feature = "serde", serde(default))]
    pub vertex_location: Option<Box<str>>,
    /// When the call was billed, for off-peak windows
    pub at: jiff::Timestamp,
}

/// `data_residency`, lowercased by the caller
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum DataResidency {
    Eu,
    Us,
    Fedramp,
}

/// Whether the cost-map discount and margin apply. `completion_cost` applies them, `cost_per_token` does not
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(tag = "policy", rename_all = "snake_case")
)]
pub enum AdjustmentPolicy {
    None,
    Apply {
        /// `custom_llm_provider` of the call, which keys both the discount and the margin
        #[cfg_attr(feature = "serde", serde(default))]
        provider: Option<Box<str>>,
        /// The model the discount is keyed on when it is not the candidate that priced, as for custom pricing
        #[cfg_attr(feature = "serde", serde(default))]
        model: Option<Box<str>>,
        #[cfg_attr(feature = "serde", serde(default))]
        region: Option<Box<str>>,
    },
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct ReportedCost {
    /// Which field stated it, such as `usage.cost`
    pub source: Box<str>,
    pub usd: f64,
}

impl Basis {
    /// The residency uplift the call names
    pub fn residency(&self) -> Option<Residency> {
        match self.data_residency? {
            DataResidency::Eu => Some(Residency::Eu),
            DataResidency::Us => Some(Residency::Us),
            DataResidency::Fedramp => None,
        }
    }

    pub fn fedramp(&self) -> bool {
        self.data_residency == Some(DataResidency::Fedramp)
    }

    /// `get_vertex_regional_endpoint_uplift`: any location but `global`
    pub fn non_global_endpoint(&self) -> bool {
        self.vertex_location
            .as_deref()
            .is_some_and(|location| !location.eq_ignore_ascii_case("global"))
    }
}

impl From<&TokenUsage> for Usage {
    /// The quantities `calculate` bills, each under its meter
    fn from(usage: &TokenUsage) -> Self {
        let read_mode = if usage.cache_read.explicit {
            CacheReadMode::Explicit
        } else {
            CacheReadMode::Implicit
        };
        let input = by_kind(usage.input)
            .into_iter()
            .map(|(kind, tokens)| (Meter::Input(InputUnit::Token(kind)), tokens));
        let output = by_kind(usage.output)
            .into_iter()
            .map(|(kind, tokens)| (Meter::Output(OutputUnit::Token(kind)), tokens));
        let cache_read = [
            (TokenKind::Text, usage.cache_read.text),
            (TokenKind::Audio, usage.cache_read.audio),
            (TokenKind::Image, usage.cache_read.image),
        ]
        .map(|(kind, tokens)| {
            let mode = read_mode;
            (Meter::CacheRead { kind, mode }, tokens)
        });
        let cache_write = [
            (CacheTtl::Default, usage.cache_write.default),
            (CacheTtl::OneHour, usage.cache_write.one_hour),
            (CacheTtl::TwelveHours, usage.cache_write.twelve_hours),
        ]
        .map(|(ttl, tokens)| {
            let kind = TokenKind::Text;
            (Meter::CacheWrite { kind, ttl }, tokens)
        });
        let other = [
            (Meter::REASONING, usage.reasoning),
            (Meter::Input(InputUnit::Character), usage.input_characters),
            (Meter::Input(InputUnit::Image), usage.input_images),
            (
                Meter::Input(InputUnit::Query { over_results: None }),
                usage.queries,
            ),
        ];
        let seconds = [
            (
                Meter::Input(InputUnit::AudioSecond),
                usage.input_audio_seconds,
            ),
            (
                Meter::Input(InputUnit::VideoSecond { over_seconds: None }),
                usage.input_video_seconds,
            ),
        ]
        .into_iter()
        .filter(|(_, seconds)| *seconds > 0.0)
        .map(|(meter, seconds)| (meter, Quantity::Duration(Duration::from_secs_f64(seconds))));
        Usage::new(
            usage.prompt_tokens,
            input
                .chain(cache_read)
                .chain(cache_write)
                .chain(output)
                .chain(other)
                .map(|(meter, units)| (meter, Quantity::Count(units)))
                .chain(seconds),
        )
    }
}

fn by_kind(modalities: Modalities) -> Vec<(TokenKind, u64)> {
    vec![
        (TokenKind::Text, modalities.text),
        (TokenKind::Audio, modalities.audio),
        (TokenKind::Image, modalities.image),
        (TokenKind::Video, modalities.video),
    ]
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::anthropic("anthropic", Provider::Anthropic)]
    #[case::bedrock("bedrock", Provider::Bedrock)]
    #[case::vertex("vertex_ai", Provider::VertexAi)]
    #[case::azure_ai("azure_ai", Provider::AzureAi)]
    #[case::bedrock_mantle("bedrock_mantle", Provider::BedrockMantle)]
    #[case::other("openai", Provider::Other("openai".to_owned()))]
    fn a_provider_parses_its_custom_llm_provider_spelling(
        #[case] written: &str,
        #[case] expected: Provider,
    ) {
        assert_eq!(written.parse::<Provider>(), Ok(expected.clone()));
        assert_eq!(expected.to_string(), written);
    }

    #[rstest]
    #[case::global(Some("GLOBAL"), false)]
    #[case::regional(Some("us-east5"), true)]
    #[case::none(None, false)]
    fn only_a_non_global_location_is_a_regional_endpoint(
        #[case] location: Option<&str>,
        #[case] expected: bool,
    ) {
        let basis = Basis {
            service_tier: ServiceTier::Standard,
            data_residency: None,
            vertex_location: location.map(Into::into),
            at: jiff::Timestamp::UNIX_EPOCH,
        };
        assert_eq!(basis.non_global_endpoint(), expected);
    }

    #[rstest]
    fn billed_usage_keys_explicit_reads_and_drops_empty_meters() {
        let usage = TokenUsage {
            prompt_tokens: 100,
            input: Modalities {
                text: 10,
                ..Modalities::default()
            },
            cache_read: CacheReads {
                text: 60,
                explicit: true,
                ..CacheReads::default()
            },
            cache_write: CacheWrites {
                one_hour: 30,
                ..CacheWrites::default()
            },
            ..TokenUsage::default()
        };
        let billed = Usage::from(&usage);

        assert_eq!(
            billed.quantities,
            BTreeMap::from([
                (Meter::TEXT_INPUT, Quantity::Count(10)),
                (
                    Meter::CacheRead {
                        kind: TokenKind::Text,
                        mode: CacheReadMode::Explicit,
                    },
                    Quantity::Count(60),
                ),
                (
                    Meter::CacheWrite {
                        kind: TokenKind::Text,
                        ttl: CacheTtl::OneHour,
                    },
                    Quantity::Count(30),
                ),
            ])
        );
    }
}
