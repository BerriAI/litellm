//! Price data types lowered from a catalog entry (spec §6.4, §8.8).
//! Rates are always per single usage unit; tier selection and fallback land in Task 16.

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use rust_decimal::Decimal;

use crate::cost::meter::Meter;
use crate::cost::schedule::Schedule;
use crate::money::UnitPrice;
use crate::usage::ServiceTier;

/// Rate tier a price applies to (`_flex`, `_priority`, ...). Batch and decisions are channels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RateTier {
    #[default]
    Standard,
    Priority,
    Flex,
    Ultrafast,
    Balanced,
}

/// Prompt-token band a price applies to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Band {
    #[default]
    Base,
    OverPromptTokens(NonZeroU64),
}

impl Band {
    /// A zero floor is the base band.
    pub fn over_prompt_tokens(tokens: u64) -> Band {
        NonZeroU64::new(tokens).map_or(Band::Base, Band::OverPromptTokens)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct When {
    pub tier: RateTier,
    pub band: Band,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Channel {
    #[default]
    Online,
    Batch,
    Decisions,
}

impl From<ServiceTier> for (Channel, RateTier) {
    fn from(tier: ServiceTier) -> (Channel, RateTier) {
        match tier {
            ServiceTier::Standard => (Channel::Online, RateTier::Standard),
            ServiceTier::Batch => (Channel::Batch, RateTier::Standard),
            ServiceTier::Flex => (Channel::Online, RateTier::Flex),
            ServiceTier::Priority => (Channel::Online, RateTier::Priority),
            ServiceTier::Ultrafast => (Channel::Online, RateTier::Ultrafast),
            ServiceTier::Balanced => (Channel::Online, RateTier::Balanced),
            ServiceTier::Decisions => (Channel::Decisions, RateTier::Standard),
        }
    }
}

/// Key of one rate: a meter on a channel at a tier and band.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Price {
    pub meter: Meter,
    pub channel: Channel,
    pub when: When,
}

impl Price {
    pub fn online(meter: Meter, when: When) -> Price {
        Price {
            meter,
            channel: Channel::Online,
            when,
        }
    }
}

/// Unit the row bills text in; `Character` only when the row prices characters and not tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TextUnit {
    #[default]
    Token,
    Character,
}

/// Whether a band's floor is in the band; xAI rows bill the band from the floor itself.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BandEdge {
    #[default]
    Exclusive,
    Inclusive,
}

/// Rate a cache read borrows when the row has no cache-read price.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CacheReadFallback {
    #[default]
    InputRate,
    HalfInputRate,
}

/// Whether a row with no token price is priced by wall clock, from its `mode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WallClock {
    Never,
    #[default]
    ResponseTime,
    AudioFile,
}

/// From `web_search_billing_unit`: per query or once per prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WebSearchUnit {
    PerQuery,
    #[default]
    PerPrompt,
}

/// Whether `tiered_pricing` bills each meter in its own tier or the whole call in one tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TierScope {
    #[default]
    PerMeter,
    WholeCall,
}

/// Row attributes pricing reads, lowered from the row and its provider.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Billing {
    pub text_unit: TextUnit,
    pub band_edge: BandEdge,
    pub cache_read_fallback: CacheReadFallback,
    pub wall_clock: WallClock,
    pub web_search: WebSearchUnit,
    pub tier_scope: TierScope,
}

/// `search_free_requests`: a free quota counted per `(credential, shared_group, period)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreeRequests {
    pub count: u64,
    pub period: String,
    pub shared_group: Option<String>,
}

/// Off-peak rates; at least one is set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffPeakRates {
    pub input: Option<UnitPrice>,
    pub output: Option<UnitPrice>,
    pub cache_read: Option<UnitPrice>,
    pub explicit_cache_read: Option<UnitPrice>,
    pub cache_write: Option<UnitPrice>,
    pub reasoning: Option<UnitPrice>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffPeak {
    schedule: Schedule,
    rates: OffPeakRates,
}

impl OffPeak {
    /// `None` when no off-peak rate is set.
    pub fn new(schedule: Schedule, rates: OffPeakRates) -> Option<OffPeak> {
        (rates != OffPeakRates::default()).then_some(OffPeak { schedule, rates })
    }

    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    pub fn rates(&self) -> &OffPeakRates {
        &self.rates
    }
}

/// Residency regions with a processing uplift.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Residency {
    Eu,
    Us,
}

/// Which call fact picks which multiplier in `Adjustments`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Uplift {
    /// OpenAI data residency, from `regional_processing_uplift_multiplier_{eu,us}`.
    Residency(Residency),
    /// Vertex non-global endpoint, from `regional_endpoint_uplift_multiplier`.
    NonGlobalEndpoint,
}

/// Amount multipliers by uplift; every multiplier is at least 1.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Adjustments(BTreeMap<Uplift, Decimal>);

impl Adjustments {
    pub fn new(uplifts: impl IntoIterator<Item = (Uplift, Decimal)>) -> Adjustments {
        Adjustments(uplifts.into_iter().collect())
    }

    pub fn get(&self, uplift: &Uplift) -> Option<Decimal> {
        self.0.get(uplift).copied()
    }
}

/// All rates of one catalog entry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prices {
    rates: BTreeMap<Price, UnitPrice>,
    off_peak: Option<OffPeak>,
    billing: Billing,
    free_requests: Option<FreeRequests>,
}

impl Prices {
    pub fn new(
        rates: BTreeMap<Price, UnitPrice>,
        off_peak: Option<OffPeak>,
        billing: Billing,
        free_requests: Option<FreeRequests>,
    ) -> Prices {
        Prices {
            rates,
            off_peak,
            billing,
            free_requests,
        }
    }

    pub fn get(&self, price: &Price) -> Option<UnitPrice> {
        self.rates.get(price).copied()
    }

    pub fn off_peak(&self) -> Option<&OffPeak> {
        self.off_peak.as_ref()
    }

    pub fn billing(&self) -> Billing {
        self.billing
    }

    pub fn free_requests(&self) -> Option<&FreeRequests> {
        self.free_requests.as_ref()
    }

    /// The online rate for `meter` at exactly `(tier, band)`; Task 16 adds the fallback order.
    pub fn rate(&self, meter: &Meter, tier: RateTier, band: Band) -> Option<UnitPrice> {
        self.get(&Price::online(meter.clone(), When { tier, band }))
    }
}
