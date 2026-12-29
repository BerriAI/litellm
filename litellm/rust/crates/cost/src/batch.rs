//! One line of a batch job, Python's `batch_cost_calculator`. A batch reads the row's `_batches` prices. A price the
//! row leaves out is half the online one, and how much is derived depends on whether the row sets a batch input
//! price: a row without one discounts every input kind, bills audio at the batch text rate, and bills a cache read
//! it has no price for at zero, while a row with one keeps its online cache prices and discounts only audio. Output
//! is always discounted
//!
//! A price the row lists in prompt bands (`_above_<n>_tokens`) is read at the highest band the line's prompt
//! reaches. A batch price reads the batch bands, an online price it falls back to reads the online ones, and the
//! audio prices read both, taking the batch price of the band reached or the flat one when that band has none
//!
//! A call with a residency, FedRAMP, or Vertex AI location, a row the caller resolved, and a reported cost answer
//! `NotPorted`

use crate::metered;
use crate::money::{UnitPrice, Usd};
use crate::price::Uplift;
use crate::price::{
    Band, BandEdge, CacheReadMode, CacheTtl, Channel, InputUnit, Meter, OutputUnit, Price, Prices,
    TokenKind, When,
};
use crate::priced::{Line, Quantity, Side};
use crate::query::{Kind, PriceSource, TokensQuery};
use crate::receipt::{PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowSource};

const ZERO: UnitPrice = UnitPrice::FREE;
const AUDIO_INPUT: Meter = Meter::Input(InputUnit::Token(TokenKind::Audio));
const IMAGE_INPUT: Meter = Meter::Input(InputUnit::Token(TokenKind::Image));
const VIDEO_INPUT: Meter = Meter::Input(InputUnit::Token(TokenKind::Video));
const IMAGE_OUTPUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Image));
const AUDIO_CACHE_READ: Meter = Meter::CacheRead {
    kind: TokenKind::Audio,
    mode: CacheReadMode::Implicit,
};
const IMAGE_CACHE_READ: Meter = Meter::CacheRead {
    kind: TokenKind::Image,
    mode: CacheReadMode::Implicit,
};
const HOUR_WRITE: Meter = Meter::CacheWrite {
    kind: TokenKind::Text,
    ttl: CacheTtl::OneHour,
};
const TWELVE_HOUR_WRITE: Meter = Meter::CacheWrite {
    kind: TokenKind::Text,
    ttl: CacheTtl::TwelveHours,
};

/// The prices one batch line reads off a row, at the bands its prompt reaches
struct Rates<'a> {
    prices: &'a Prices,
    prompt_tokens: u64,
    sets_input: bool,
}

/// Which side of a band's floor a prompt of exactly that many tokens falls on
#[derive(Clone, Copy, PartialEq)]
enum Edge {
    Exclusive,
    OfTheRow,
}

impl<'a> Rates<'a> {
    fn new(prices: &'a Prices, prompt_tokens: u64) -> Self {
        let unset = Self {
            prices,
            prompt_tokens,
            sets_input: false,
        };
        let sets_input = unset.listed(&Meter::TEXT_INPUT).is_some()
            || unset
                .top_band(&Meter::TEXT_INPUT, &[Channel::Batch], Edge::OfTheRow)
                .is_some();
        Self {
            sets_input,
            ..unset
        }
    }

    fn reaches(&self, band: Band, edge: Edge) -> bool {
        match band {
            Band::Base => false,
            Band::OverPromptTokens(floor) => {
                self.prompt_tokens > floor.get()
                    || (edge == Edge::OfTheRow
                        && self.prices.billing().band_edge == BandEdge::Inclusive
                        && self.prompt_tokens == floor.get())
            }
        }
    }

    /// The highest band the prompt reaches among the bands `meter` is priced in through `channels`
    fn top_band(&self, meter: &Meter, channels: &[Channel], edge: Edge) -> Option<Band> {
        self.prices
            .iter()
            .filter(|(price, _)| {
                price.meter == *meter
                    && channels.contains(&price.channel)
                    && price.when.tier == When::default().tier
                    && self.reaches(price.when.band, edge)
            })
            .map(|(price, _)| price.when.band)
            .max()
    }

    fn at(&self, meter: &Meter, channel: Channel, band: Band) -> Option<UnitPrice> {
        self.prices.get(&Price {
            meter: meter.clone(),
            channel,
            when: When {
                band,
                ..When::default()
            },
        })
    }

    /// The batch price of the highest batch band reached, `flat` under every band
    fn banded(&self, meter: &Meter, flat: Option<UnitPrice>) -> Option<UnitPrice> {
        match self.top_band(meter, &[Channel::Batch], Edge::OfTheRow) {
            Some(band) => self.at(meter, Channel::Batch, band),
            None => flat,
        }
    }

    /// The online price at the highest online band reached
    fn online_banded(&self, meter: &Meter) -> Option<UnitPrice> {
        match self.top_band(meter, &[Channel::Online], Edge::Exclusive) {
            Some(band) => self.at(meter, Channel::Online, band),
            None => self.online(meter),
        }
    }

    /// The batch price of the highest band reached, online or batch, and `flat` when that band has none. `halves`
    /// derives the band's batch price from its online one
    fn either_banded(
        &self,
        meter: &Meter,
        edge: Edge,
        halves: bool,
        flat: Option<UnitPrice>,
    ) -> Option<UnitPrice> {
        let Some(band) = self.top_band(meter, &[Channel::Online, Channel::Batch], edge) else {
            return flat;
        };
        self.at(meter, Channel::Batch, band)
            .or_else(|| {
                halves
                    .then(|| self.at(meter, Channel::Online, band))
                    .flatten()
                    .map(UnitPrice::halved)
            })
            .or(flat)
    }

    fn online(&self, meter: &Meter) -> Option<UnitPrice> {
        self.prices
            .get(&Price::online(meter.clone(), When::default()))
    }

    fn listed(&self, meter: &Meter) -> Option<UnitPrice> {
        self.prices.get(&Price {
            meter: meter.clone(),
            channel: Channel::Batch,
            when: When::default(),
        })
    }

    fn discounted(&self, meter: &Meter) -> Option<UnitPrice> {
        self.listed(meter)
            .or_else(|| Some(self.online(meter)?.halved()))
    }

    /// `discounted`, for a price only a row with no batch input price derives
    fn input_kind(&self, meter: &Meter) -> Option<UnitPrice> {
        if self.sets_input {
            self.listed(meter)
        } else {
            self.discounted(meter)
        }
    }

    fn input(&self) -> Option<UnitPrice> {
        self.banded(&Meter::TEXT_INPUT, self.discounted(&Meter::TEXT_INPUT))
    }

    /// The row's own audio price first, read on an exclusive edge, then the one derived for it
    fn audio(&self) -> Option<UnitPrice> {
        let listed = self.listed(&AUDIO_INPUT);
        self.either_banded(&AUDIO_INPUT, Edge::Exclusive, false, listed)
            .or_else(|| {
                let flat = listed.or_else(|| {
                    self.online(&AUDIO_INPUT)?;
                    if self.sets_input {
                        self.discounted(&AUDIO_INPUT)
                    } else {
                        self.discounted(&Meter::TEXT_INPUT)
                    }
                });
                self.either_banded(
                    &AUDIO_INPUT,
                    Edge::OfTheRow,
                    self.sets_input && listed.is_none(),
                    flat,
                )
            })
    }

    fn batch_cache_read(&self) -> Option<UnitPrice> {
        let flat = self.input_kind(&Meter::CACHE_READ).or_else(|| {
            (!self.sets_input && self.online(&Meter::TEXT_INPUT).is_some()).then_some(ZERO)
        });
        self.banded(&Meter::CACHE_READ, flat)
    }

    fn cache_read(&self) -> Option<UnitPrice> {
        self.batch_cache_read()
            .or_else(|| self.online_banded(&Meter::CACHE_READ))
    }

    fn cached_modality(&self, meter: &Meter, batch: Option<UnitPrice>) -> Option<UnitPrice> {
        batch
            .or_else(|| self.batch_cache_read())
            .or_else(|| self.online_banded(meter))
            .or_else(|| self.cache_read())
    }

    fn cached_audio(&self) -> Option<UnitPrice> {
        let flat = self.input_kind(&AUDIO_CACHE_READ);
        self.cached_modality(
            &AUDIO_CACHE_READ,
            self.either_banded(&AUDIO_CACHE_READ, Edge::Exclusive, false, flat),
        )
    }

    fn cached_image(&self) -> Option<UnitPrice> {
        self.cached_modality(
            &IMAGE_CACHE_READ,
            self.banded(&IMAGE_CACHE_READ, self.input_kind(&IMAGE_CACHE_READ)),
        )
    }
}

pub(crate) fn price<S: RowSource>(source: &S, query: &TokensQuery) -> PriceOutcome {
    let header = &query.header;
    let basis = &header.basis;
    if header.reported.is_some() {
        return Unpriced::NotPorted(Kind::BatchLine).into();
    }
    let found = match &header.source {
        PriceSource::Catalog => header.candidates.iter().find_map(|candidate| {
            let at = source.resolve(candidate)?;
            Some((candidate, source.row(&at)?, at))
        }),
        PriceSource::Row { row: at, .. } => header
            .candidates
            .first()
            .and_then(|candidate| Some((candidate, source.row(at)?, at.clone()))),
        _ => return Unpriced::NotPorted(Kind::BatchLine).into(),
    };
    let Some((candidate, row, at)) = found else {
        return Unpriced::NoRow {
            tried: header.candidates.clone(),
        }
        .into();
    };
    let prices = row.prices().flat();
    let rates = Rates::new(prices, query.usage.prompt_tokens);
    let lines: Vec<Line> = prompt_lines(&rates, query)
        .into_iter()
        .chain(completion_lines(&rates, query))
        .collect();
    let side = |side: Side| {
        lines
            .iter()
            .filter(|line| line.side == side)
            .fold(Usd::ZERO, |total, line| total + line.amount)
    };
    let factor = |uplift: Option<Uplift>| {
        uplift
            .and_then(|uplift| row.adjustments().get(&uplift))
            .map_or(1.0, |multiplier| multiplier.get())
    };
    let residency = factor(basis.residency().map(Uplift::Residency))
        * factor(basis.fedramp().then_some(Uplift::FedrampEndpoint));
    let endpoint = factor(
        basis
            .non_global_endpoint()
            .then_some(Uplift::NonGlobalEndpoint),
    );
    let uplifted = |amount: Usd| Usd::new(amount.get() * residency * endpoint).unwrap_or(Usd::ZERO);
    metered::settled(
        source,
        header,
        Receipt {
            candidate: Some(candidate.clone()),
            row: Some(at),
            prompt: uplifted(side(Side::Prompt)),
            completion: uplifted(side(Side::Completion)),
            lines,
            ..metered::empty(header)
        },
    )
    .into()
}

fn line(meter: Meter, tokens: u64, unit_price: UnitPrice, side: Side) -> Line {
    Line {
        meter,
        quantity: Quantity::Count(tokens),
        unit_price,
        amount: unit_price * Quantity::Count(tokens),
        fallback_from: None,
        side,
    }
}

/// A cached or written token the row has no price for is billed as text input, as is a row with no input price
/// billing nothing at all
fn prompt_lines(rates: &Rates<'_>, query: &TokensQuery) -> Vec<Line> {
    let Some(input) = rates.input() else {
        return Vec::new();
    };
    let usage = &query.usage;
    let (reads, writes) = (&usage.cache_read, &usage.cache_write);
    let cache_read = rates.cache_read();
    let cached_audio = rates.cached_audio();
    let cached_image = rates.cached_image();
    let write = rates.banded(&Meter::CACHE_WRITE, rates.input_kind(&Meter::CACHE_WRITE));
    let hour_write = rates.banded(&HOUR_WRITE, rates.listed(&HOUR_WRITE));
    let twelve_hour_write = rates.banded(&TWELVE_HOUR_WRITE, rates.listed(&TWELVE_HOUR_WRITE));
    let bills_writes = write.is_some() || hour_write.is_some() || twelve_hour_write.is_some();
    let written = writes.default + writes.one_hour + writes.twelve_hours;
    let unpriced = [
        (cache_read.is_none(), reads.text),
        (cached_audio.is_none(), reads.audio),
        (cached_image.is_none(), reads.image),
        (!bills_writes, written),
    ]
    .into_iter()
    .filter_map(|(unpriced, tokens)| unpriced.then_some(tokens))
    .sum::<u64>();
    let write = write.unwrap_or(input);
    let prompt = |meter: Meter, tokens: u64, rate: Option<UnitPrice>| {
        rate.map(|rate| line(meter, tokens, rate, Side::Prompt))
    };
    [
        prompt(Meter::TEXT_INPUT, usage.input.text + unpriced, Some(input)),
        prompt(
            AUDIO_INPUT,
            usage.input.audio,
            rates.audio().or(Some(input)),
        ),
        prompt(
            IMAGE_INPUT,
            usage.input.image,
            rates.listed(&IMAGE_INPUT).or(Some(input)),
        ),
        prompt(
            VIDEO_INPUT,
            usage.input.video,
            rates.listed(&VIDEO_INPUT).or(Some(input)),
        ),
        prompt(Meter::CACHE_READ, reads.text, cache_read),
        prompt(AUDIO_CACHE_READ, reads.audio, cached_audio),
        prompt(IMAGE_CACHE_READ, reads.image, cached_image),
        prompt(
            Meter::CACHE_WRITE,
            writes.default,
            bills_writes.then_some(write),
        ),
        prompt(
            HOUR_WRITE,
            writes.one_hour,
            bills_writes.then_some(hour_write.unwrap_or(write)),
        ),
        prompt(
            TWELVE_HOUR_WRITE,
            writes.twelve_hours,
            bills_writes.then_some(twelve_hour_write.unwrap_or(write)),
        ),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn completion_lines(rates: &Rates<'_>, query: &TokensQuery) -> Vec<Line> {
    let output = &query.usage.output;
    let text = rates
        .banded(&Meter::TEXT_OUTPUT, rates.discounted(&Meter::TEXT_OUTPUT))
        .unwrap_or(ZERO);
    let image = rates.discounted(&IMAGE_OUTPUT).unwrap_or(text);
    vec![
        line(
            Meter::TEXT_OUTPUT,
            output.text + output.audio + output.video + query.usage.reasoning,
            text,
            Side::Completion,
        ),
        line(IMAGE_OUTPUT, output.image, image, Side::Completion),
    ]
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::query::{CacheReads, CacheWrites, Modalities, Provider, TokenUsage};
    use crate::testing::{
        TestRow, TestSource, channel_over, text_row, tokens_query, total_of, unit_row, usage,
    };

    fn priced(row: TestRow, usage: TokenUsage) -> f64 {
        let source = TestSource::with_row("m", row);
        total_of(price(
            &source,
            &tokens_query(Provider::Other("openai".into()), "m", usage),
        ))
    }

    fn batch_row(online: &[(Meter, f64)], batch: &[(Meter, f64)]) -> TestRow {
        TestRow {
            prices: channel_over(unit_row(online).prices, Channel::Batch, batch),
            ..TestRow::default()
        }
    }

    fn cached(text: u64, read: u64, written: u64) -> TokenUsage {
        TokenUsage {
            prompt_tokens: text + read + written,
            input: Modalities {
                text,
                ..Modalities::default()
            },
            cache_read: CacheReads {
                text: read,
                ..CacheReads::default()
            },
            cache_write: CacheWrites {
                default: written,
                ..CacheWrites::default()
            },
            ..TokenUsage::default()
        }
    }

    #[rstest]
    #[case::no_batch_price_is_half_the_online_rate(&[], 15.0)]
    #[case::a_batch_input_price_replaces_the_half(&[(Meter::TEXT_INPUT, 0.25)], 12.5)]
    #[case::a_batch_output_price_replaces_the_half(&[(Meter::TEXT_OUTPUT, 0.0)], 5.0)]
    fn a_batch_line_bills_the_batch_price_or_half_the_online_one(
        #[case] batch: &[(Meter, f64)],
        #[case] expected: f64,
    ) {
        let row = batch_row(
            &[(Meter::TEXT_INPUT, 1.0), (Meter::TEXT_OUTPUT, 2.0)],
            batch,
        );
        assert_eq!(priced(row, usage(10, 10)), expected);
    }

    #[rstest]
    #[case::a_derived_read_is_half_the_online_read(&[(Meter::CACHE_READ, 0.5)], &[], 7.5)]
    #[case::a_read_with_no_price_is_free(&[], &[], 5.0)]
    #[case::a_set_batch_input_keeps_the_online_read(
        &[(Meter::CACHE_READ, 0.5)],
        &[(Meter::TEXT_INPUT, 0.5)],
        10.0
    )]
    #[case::a_set_batch_input_bills_an_unpriced_read_as_text(&[], &[(Meter::TEXT_INPUT, 0.5)], 10.0)]
    #[case::a_batch_read_price_wins(&[(Meter::CACHE_READ, 0.5)], &[(Meter::CACHE_READ, 0.1)], 6.0)]
    fn cache_reads_follow_whether_the_row_sets_a_batch_input_price(
        #[case] online: &[(Meter, f64)],
        #[case] batch: &[(Meter, f64)],
        #[case] expected: f64,
    ) {
        let online = [&[(Meter::TEXT_INPUT, 1.0)], online].concat();
        assert_eq!(
            priced(batch_row(&online, batch), cached(10, 10, 0)),
            expected
        );
    }

    #[rstest]
    #[case::a_derived_write_is_half_the_online_write(&[(Meter::CACHE_WRITE, 2.0)], &[], 15.0)]
    #[case::a_write_with_no_price_is_text_input(&[], &[], 10.0)]
    #[case::a_set_batch_input_does_not_derive_a_write(
        &[(Meter::CACHE_WRITE, 2.0)],
        &[(Meter::TEXT_INPUT, 0.5)],
        10.0
    )]
    #[case::an_hour_batch_price_bills_default_writes_at_the_input_rate(&[], &[(HOUR_WRITE, 3.0)], 10.0)]
    fn cache_writes_bill_their_batch_price(
        #[case] online: &[(Meter, f64)],
        #[case] batch: &[(Meter, f64)],
        #[case] expected: f64,
    ) {
        let online = [&[(Meter::TEXT_INPUT, 1.0)], online].concat();
        assert_eq!(
            priced(batch_row(&online, batch), cached(10, 0, 10)),
            expected
        );
    }

    #[rstest]
    #[case::audio_without_a_price_is_text(&[], &[], 10.0)]
    #[case::derived_audio_is_the_batch_text_rate(&[(AUDIO_INPUT, 8.0)], &[], 10.0)]
    #[case::a_set_batch_input_halves_online_audio(&[(AUDIO_INPUT, 8.0)], &[(Meter::TEXT_INPUT, 0.5)], 45.0)]
    #[case::a_batch_audio_price_wins(&[(AUDIO_INPUT, 8.0)], &[(AUDIO_INPUT, 3.0)], 35.0)]
    fn audio_input_follows_whether_the_row_sets_a_batch_input_price(
        #[case] online: &[(Meter, f64)],
        #[case] batch: &[(Meter, f64)],
        #[case] expected: f64,
    ) {
        let online = [&[(Meter::TEXT_INPUT, 1.0)], online].concat();
        let usage = TokenUsage {
            prompt_tokens: 20,
            input: Modalities {
                text: 10,
                audio: 10,
                ..Modalities::default()
            },
            ..TokenUsage::default()
        };
        assert_eq!(priced(batch_row(&online, batch), usage), expected);
    }

    #[rstest]
    #[case::image_output_without_a_price_is_text(&[], 20.0)]
    #[case::image_output_is_half_its_online_price(&[(IMAGE_OUTPUT, 6.0)], 40.0)]
    fn image_output_bills_its_own_rate(#[case] online: &[(Meter, f64)], #[case] expected: f64) {
        let online = [
            &[(Meter::TEXT_INPUT, 1.0), (Meter::TEXT_OUTPUT, 2.0)],
            online,
        ]
        .concat();
        let usage = TokenUsage {
            output: Modalities {
                text: 10,
                image: 10,
                ..Modalities::default()
            },
            ..TokenUsage::default()
        };
        assert_eq!(priced(batch_row(&online, &[]), usage), expected);
    }

    #[rstest]
    fn a_row_with_no_input_price_bills_only_output() {
        assert_eq!(
            priced(batch_row(&[(Meter::TEXT_OUTPUT, 2.0)], &[]), usage(10, 10)),
            10.0
        );
    }

    /// A row listing `(meter, channel, band floor, rate)` prices, on xAI's inclusive band edge when `inclusive`
    fn banded_row(listed: &[(Meter, Channel, u64, f64)], inclusive: bool) -> TestRow {
        let rates = listed
            .iter()
            .map(|(meter, channel, floor, rate)| {
                (
                    Price {
                        meter: meter.clone(),
                        channel: *channel,
                        when: When {
                            band: Band::over_prompt_tokens(*floor),
                            ..When::default()
                        },
                    },
                    UnitPrice::new(*rate).unwrap(),
                )
            })
            .collect();
        let billing = crate::price::Billing {
            band_edge: if inclusive {
                BandEdge::Inclusive
            } else {
                BandEdge::Exclusive
            },
            ..crate::price::Billing::default()
        };
        TestRow {
            prices: Prices::new(rates, None, billing),
            ..TestRow::default()
        }
    }

    const ONLINE: Channel = Channel::Online;
    const BATCH: Channel = Channel::Batch;

    #[rstest]
    #[case::under_the_band_is_the_flat_batch_price(100, false, 100.0)]
    #[case::at_the_floor_is_still_flat(200, false, 200.0)]
    #[case::over_the_floor_is_the_band_price(201, false, 804.0)]
    #[case::an_inclusive_edge_takes_the_floor(200, true, 800.0)]
    fn a_batch_input_band_prices_a_prompt_that_reaches_it(
        #[case] prompt: u64,
        #[case] inclusive: bool,
        #[case] expected: f64,
    ) {
        let row = banded_row(
            &[
                (Meter::TEXT_INPUT, ONLINE, 0, 2.0),
                (Meter::TEXT_INPUT, BATCH, 0, 1.0),
                (Meter::TEXT_INPUT, BATCH, 200, 4.0),
            ],
            inclusive,
        );
        assert_eq!(priced(row, usage(prompt, 0)), expected);
    }

    #[rstest]
    #[case::a_batch_band_alone_leaves_the_flat_price_derived(100, 100.0)]
    #[case::a_reached_batch_band_sets_the_input_price(300, 1200.0)]
    fn a_row_with_only_a_banded_batch_input_price(#[case] prompt: u64, #[case] expected: f64) {
        let row = banded_row(
            &[
                (Meter::TEXT_INPUT, ONLINE, 0, 2.0),
                (Meter::TEXT_INPUT, BATCH, 200, 4.0),
            ],
            false,
        );
        assert_eq!(priced(row, usage(prompt, 0)), expected);
    }

    #[rstest]
    #[case::an_online_band_with_no_batch_price_is_the_flat_batch_price(&[], 30.0)]
    #[case::the_band_s_batch_price_wins(&[(AUDIO_INPUT, BATCH, 200, 7.0)], 70.0)]
    fn audio_reads_the_highest_band_of_either_channel(
        #[case] listed: &[(Meter, Channel, u64, f64)],
        #[case] expected: f64,
    ) {
        let row = banded_row(
            &[
                &[
                    (Meter::TEXT_INPUT, ONLINE, 0, 2.0),
                    (AUDIO_INPUT, ONLINE, 0, 10.0),
                    (AUDIO_INPUT, ONLINE, 200, 20.0),
                    (AUDIO_INPUT, BATCH, 0, 3.0),
                ],
                listed,
            ]
            .concat(),
            false,
        );
        let usage = TokenUsage {
            prompt_tokens: 300,
            input: Modalities {
                audio: 10,
                ..Modalities::default()
            },
            ..TokenUsage::default()
        };
        assert_eq!(priced(row, usage), expected);
    }

    #[rstest]
    fn a_set_batch_input_price_halves_the_online_audio_band() {
        let row = banded_row(
            &[
                (Meter::TEXT_INPUT, ONLINE, 0, 2.0),
                (Meter::TEXT_INPUT, BATCH, 0, 1.0),
                (AUDIO_INPUT, ONLINE, 0, 10.0),
                (AUDIO_INPUT, ONLINE, 200, 20.0),
            ],
            false,
        );
        let usage = TokenUsage {
            prompt_tokens: 300,
            input: Modalities {
                audio: 10,
                ..Modalities::default()
            },
            ..TokenUsage::default()
        };
        assert_eq!(priced(row, usage), 100.0);
    }

    #[rstest]
    fn an_unpriced_batch_cache_read_falls_back_to_the_online_band() {
        let row = banded_row(
            &[
                (Meter::TEXT_INPUT, ONLINE, 0, 2.0),
                (Meter::TEXT_INPUT, BATCH, 0, 1.0),
                (Meter::CACHE_READ, ONLINE, 0, 0.5),
                (Meter::CACHE_READ, ONLINE, 200, 0.75),
            ],
            false,
        );
        assert_eq!(priced(row, cached(200, 100, 0)), 275.0);
    }

    #[rstest]
    #[case::a_residency(Some(crate::query::DataResidency::Eu), None, 16.5)]
    #[case::the_fedramp_endpoint(Some(crate::query::DataResidency::Fedramp), None, 18.0)]
    #[case::a_regional_endpoint(None, Some("us-east1"), 22.5)]
    #[case::the_global_endpoint(None, Some("global"), 15.0)]
    #[case::a_residency_on_a_regional_endpoint(
        Some(crate::query::DataResidency::Eu),
        Some("us-east1"),
        24.75
    )]
    fn a_batch_line_carries_the_uplifts_its_call_names(
        #[case] data_residency: Option<crate::query::DataResidency>,
        #[case] vertex_location: Option<&str>,
        #[case] expected: f64,
    ) {
        use crate::money::Multiplier;
        use crate::price::{Adjustments, Residency};
        let row = TestRow {
            adjustments: Adjustments::new([
                (
                    Uplift::Residency(Residency::Eu),
                    Multiplier::new(1.1).unwrap(),
                ),
                (Uplift::FedrampEndpoint, Multiplier::new(1.2).unwrap()),
                (Uplift::NonGlobalEndpoint, Multiplier::new(1.5).unwrap()),
            ]),
            ..text_row(1.0, 2.0)
        };
        let source = TestSource::with_row("m", row);
        let mut query = tokens_query(Provider::Other("openai".into()), "m", usage(10, 10));
        query.header.basis.data_residency = data_residency;
        query.header.basis.vertex_location = vertex_location.map(Into::into);
        let total = total_of(price(&source, &query));
        assert!((total - expected).abs() < 1e-9, "{total}");
    }

    #[rstest]
    fn a_reported_cost_is_not_ported() {
        let source = TestSource::with_row("m", text_row(1.0, 2.0));
        let mut query = tokens_query(Provider::Other("openai".into()), "m", usage(10, 10));
        query.header.reported = Some(crate::query::ReportedCost {
            source: "usage.cost".into(),
            usd: 1.0,
        });
        assert_eq!(
            price(&source, &query),
            Unpriced::NotPorted(Kind::BatchLine).into()
        );
    }
}
