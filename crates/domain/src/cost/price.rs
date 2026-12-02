//! Price data types lowered from a catalog entry (spec §6.4, §8.8).
//! Rates are always per single usage unit; tier and band selection with fallback live on `Prices`.

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use rust_decimal::Decimal;
use serde::Deserialize;

use crate::cost::lower::PriceError;
use crate::cost::meter::{CacheReadMode, CacheTtl, InputUnit, Meter, OutputUnit, TokenKind};
use crate::cost::schedule::Schedule;
use crate::money::{MoneyError, UnitPrice};
use crate::usage::ServiceTier;

/// One half; the cache-read rate of rows that bill it as half the input rate.
const HALF: Decimal = Decimal::from_parts(5, 0, 0, false, 1);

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

/// A rate with the channel it was priced on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelRate {
    pub price: UnitPrice,
    pub served: Channel,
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

/// From `web_search_billing_unit`: per query (the default) or once per prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WebSearchUnit {
    #[default]
    PerQuery,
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

/// The period a `search_free_requests` quota resets on; the catalog and Python
/// `search_free_tier.py` `_PERIOD_DURATION` define exactly `day` and `month`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FreePeriod {
    Day,
    Month,
}

/// `search_free_requests`: a free quota counted per `(credential, shared_group, period)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreeRequests {
    pub count: u64,
    pub period: FreePeriod,
    pub shared_group: Option<String>,
}

/// The off-peak rate slot a meter maps to; only text meters have one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OffPeakSlot {
    Input,
    Output,
    CacheRead,
    ExplicitCacheRead,
    CacheWrite,
    Reasoning,
}

impl OffPeakSlot {
    fn of(meter: &Meter) -> Option<OffPeakSlot> {
        match meter {
            Meter::Input(InputUnit::Token(TokenKind::Text)) => Some(OffPeakSlot::Input),
            Meter::Output(OutputUnit::Token(TokenKind::Text)) => Some(OffPeakSlot::Output),
            Meter::Output(OutputUnit::ReasoningToken) => Some(OffPeakSlot::Reasoning),
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Implicit,
            } => Some(OffPeakSlot::CacheRead),
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Explicit,
            } => Some(OffPeakSlot::ExplicitCacheRead),
            Meter::CacheWrite {
                kind: TokenKind::Text,
                ttl: CacheTtl::Default,
            } => Some(OffPeakSlot::CacheWrite),
            _ => None,
        }
    }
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

impl OffPeakRates {
    fn slot_mut(&mut self, slot: OffPeakSlot) -> &mut Option<UnitPrice> {
        match slot {
            OffPeakSlot::Input => &mut self.input,
            OffPeakSlot::Output => &mut self.output,
            OffPeakSlot::CacheRead => &mut self.cache_read,
            OffPeakSlot::ExplicitCacheRead => &mut self.explicit_cache_read,
            OffPeakSlot::CacheWrite => &mut self.cache_write,
            OffPeakSlot::Reasoning => &mut self.reasoning,
        }
    }

    fn slot(&self, slot: OffPeakSlot) -> Option<UnitPrice> {
        match slot {
            OffPeakSlot::Input => self.input,
            OffPeakSlot::Output => self.output,
            OffPeakSlot::CacheRead => self.cache_read,
            OffPeakSlot::ExplicitCacheRead => self.explicit_cache_read,
            OffPeakSlot::CacheWrite => self.cache_write,
            OffPeakSlot::Reasoning => self.reasoning,
        }
    }

    /// The exact off-peak rate of `meter`; no fallback to another meter.
    pub(crate) fn rate(&self, meter: &Meter) -> Option<UnitPrice> {
        OffPeakSlot::of(meter).and_then(|slot| self.slot(slot))
    }

    /// Sets the off-peak rate of `meter`; `false` when the meter has no off-peak slot.
    pub fn set(&mut self, meter: &Meter, rate: UnitPrice) -> bool {
        OffPeakSlot::of(meter).is_some_and(|slot| {
            *self.slot_mut(slot) = Some(rate);
            true
        })
    }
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

impl Uplift {
    pub const ALL: [Uplift; 3] = [
        Uplift::NonGlobalEndpoint,
        Uplift::Residency(Residency::Eu),
        Uplift::Residency(Residency::Us),
    ];

    /// The catalog field that spells this uplift.
    pub const fn catalog_key(&self) -> &'static str {
        match self {
            Uplift::NonGlobalEndpoint => "regional_endpoint_uplift_multiplier",
            Uplift::Residency(Residency::Eu) => "regional_processing_uplift_multiplier_eu",
            Uplift::Residency(Residency::Us) => "regional_processing_uplift_multiplier_us",
        }
    }
}

/// The margin and discount of the cost adjustment (§8.8) that applies to a call: every billed
/// rate is multiplied by `(1 + margin) × (1 - discount)`. `id` names the adjustment row, so the
/// settlement can record which one priced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Markup {
    pub id: String,
    pub margin: Decimal,
    pub discount: Decimal,
}

impl Markup {
    /// The rate multiplier; overflow is an error rather than a wrapped price.
    pub fn factor(&self) -> Result<Decimal, MoneyError> {
        Decimal::ONE
            .checked_add(self.margin)
            .and_then(|up| up.checked_mul(Decimal::ONE.checked_sub(self.discount)?))
            .ok_or(MoneyError::Overflow)
    }
}

/// Amount multipliers by uplift (every multiplier is at least 1) and the cost adjustment of the
/// price version, when one applies.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Adjustments {
    uplifts: BTreeMap<Uplift, Decimal>,
    markup: Option<Markup>,
}

impl Adjustments {
    /// A multiplier below 1 would discount a call below its catalog price, so it is rejected.
    pub fn new(uplifts: &[(Uplift, Decimal)]) -> Result<Adjustments, PriceError> {
        let mut factors = BTreeMap::new();
        for (uplift, factor) in uplifts {
            let field = || uplift.catalog_key().to_owned();
            if *factor < Decimal::ONE {
                return Err(PriceError::InvalidNumber { field: field() });
            }
            if factors.insert(uplift.clone(), *factor).is_some() {
                return Err(PriceError::ConflictingPrice { field: field() });
            }
        }
        Ok(Adjustments {
            uplifts: factors,
            markup: None,
        })
    }

    pub fn get(&self, uplift: &Uplift) -> Option<Decimal> {
        self.uplifts.get(uplift).copied()
    }

    /// These adjustments with the cost adjustment of the price version laid on them; the one
    /// place a margin or discount enters a price, so that the admission bound, the settlement
    /// and the estimate price the same call alike.
    pub fn with_markup(mut self, markup: Markup) -> Adjustments {
        self.markup = Some(markup);
        self
    }

    pub fn markup(&self) -> Option<&Markup> {
        self.markup.as_ref()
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

    /// These prices with the base rate of `meter` on the online channel set to `rate`, replacing
    /// the catalog's (a guardrail instance's own unit price, design §8.20.5).
    pub fn with_rate(mut self, meter: Meter, rate: UnitPrice) -> Prices {
        self.rates
            .insert(Price::online(meter, When::default()), rate);
        self
    }

    /// These prices with `over` laid on them (§8.8): a rate `over` sets replaces the same rate
    /// here, every other rate stays, and `over`'s off-peak window and free quota replace ours when
    /// it has them. The billing rules stay ours: an override entry derives its own from the few
    /// fields it lists.
    pub fn overlaid(&self, over: &Prices) -> Prices {
        let mut rates = self.rates.clone();
        rates.extend(
            over.rates
                .iter()
                .map(|(price, rate)| (price.clone(), *rate)),
        );
        Prices {
            rates,
            off_peak: over.off_peak.clone().or_else(|| self.off_peak.clone()),
            billing: self.billing,
            free_requests: over
                .free_requests
                .clone()
                .or_else(|| self.free_requests.clone()),
        }
    }

    /// The rates at the base tier and band on the online channel.
    pub fn online_base_rates(&self) -> impl Iterator<Item = (&Meter, UnitPrice)> {
        self.rates
            .iter()
            .filter(|(price, _)| price.channel == Channel::Online && price.when == When::default())
            .map(|(price, rate)| (&price.meter, *rate))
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

    /// The online prompt band a call falls in: the highest `_above_` floor the prompt passes
    /// among the prompt-band meters priced at the standard tier or at `tier`. The floor itself
    /// is in the band when `billing.band_edge` is inclusive.
    pub fn band(&self, tier: RateTier, prompt_tokens: u64) -> Band {
        let inclusive = self.billing.band_edge == BandEdge::Inclusive;
        self.rates
            .keys()
            .filter(|price| {
                price.channel == Channel::Online
                    && price.meter.sets_prompt_band()
                    && (price.when.tier == RateTier::Standard || price.when.tier == tier)
            })
            .filter_map(|price| match price.when.band {
                Band::OverPromptTokens(floor) => Some(floor.get()),
                Band::Base => None,
            })
            .filter(|floor| prompt_tokens > *floor || (inclusive && prompt_tokens == *floor))
            .max()
            .map_or(Band::Base, Band::over_prompt_tokens)
    }

    /// Whether any rate of the entry is for a meter `priced` accepts.
    pub fn prices_any(&self, priced: impl Fn(&Meter) -> bool) -> bool {
        self.rates.keys().any(|price| priced(&price.meter))
    }

    /// The rate for `meter` on exactly `channel`, tried at `(tier, band)`, `(standard, band)`,
    /// `(tier, base)` and `(standard, base)` in that order, then for the meter's fallback
    /// (`Meter::fallback`) on the same channel. A cache read the row never prices bills half the
    /// input rate when the row's billing says so. `None` is a missing price, never zero.
    /// `off_peak` rates, when given, replace the online rate of each meter they price before
    /// any tier, band or meter fallback (Python `apply_off_peak_pricing`), so a meter that
    /// borrows another meter's price borrows its off-peak rate.
    fn rate_on_channel(
        &self,
        meter: &Meter,
        channel: Channel,
        tier: RateTier,
        band: Band,
        off_peak: Option<&OffPeakRates>,
    ) -> Option<UnitPrice> {
        let whens = [
            When { tier, band },
            When {
                tier: RateTier::Standard,
                band,
            },
            When {
                tier,
                band: Band::Base,
            },
            When::default(),
        ];
        off_peak
            .filter(|_| channel == Channel::Online)
            .and_then(|rates| rates.rate(meter))
            .or_else(|| {
                whens.into_iter().find_map(|when| {
                    self.get(&Price {
                        meter: meter.clone(),
                        channel,
                        when,
                    })
                })
            })
            .or_else(|| {
                let fallback = meter.fallback()?;
                let borrowed = self.rate_on_channel(&fallback, channel, tier, band, off_peak)?;
                self.borrowed_rate(meter, borrowed)
            })
    }

    /// The single rate lookup: the rate a call made at `at` is billed for `meter` on `channel`,
    /// or on the online channel when that channel has no price (spec §8.18.6.4). `served` is
    /// the channel whose price was used: a caller records `price_tier_fallback` when
    /// `served != channel`. A meter fallback on the same channel (batch cache read -> batch
    /// input) is not a tier fallback and keeps `served == channel`. While `at` is off-peak the
    /// off-peak rates replace the online rates (spec §8.8 `off_peak_pricing`); a batch or
    /// decisions price is never replaced, and a call that falls back to the online channel
    /// gets the off-peak online rate. See `rate_on_channel` for the tier and band order.
    pub fn billed_rate(
        &self,
        meter: &Meter,
        channel: Channel,
        tier: RateTier,
        band: Band,
        at: jiff::Timestamp,
    ) -> Option<ChannelRate> {
        self.rate_with_overlay(meter, channel, tier, band, self.active_off_peak(at))
    }

    /// `billed_rate` ignoring the off-peak overlay: the rate outside every off-peak window.
    pub fn peak_rate(
        &self,
        meter: &Meter,
        channel: Channel,
        tier: RateTier,
        band: Band,
    ) -> Option<ChannelRate> {
        self.rate_with_overlay(meter, channel, tier, band, None)
    }

    fn rate_with_overlay(
        &self,
        meter: &Meter,
        channel: Channel,
        tier: RateTier,
        band: Band,
        off_peak: Option<&OffPeakRates>,
    ) -> Option<ChannelRate> {
        [channel, Channel::Online].into_iter().find_map(|served| {
            self.rate_on_channel(meter, served, tier, band, off_peak)
                .map(|price| ChannelRate { price, served })
        })
    }

    fn active_off_peak(&self, at: jiff::Timestamp) -> Option<&OffPeakRates> {
        self.off_peak
            .as_ref()
            .filter(|off_peak| off_peak.schedule.contains(at))
            .map(|off_peak| &off_peak.rates)
    }

    fn borrowed_rate(&self, meter: &Meter, input_rate: UnitPrice) -> Option<UnitPrice> {
        let half = matches!(
            meter,
            Meter::CacheRead {
                kind: TokenKind::Text,
                mode: CacheReadMode::Implicit,
            }
        ) && self.billing.cache_read_fallback == CacheReadFallback::HalfInputRate;
        if half {
            return input_rate.scaled(HALF).ok();
        }
        Some(input_rate)
    }
}
