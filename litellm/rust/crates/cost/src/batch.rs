//! One line of a batch job, Python's `batch_cost_calculator`. A batch reads the row's `_batches` prices. A price the
//! row leaves out is half the online one, and how much is derived depends on whether the row sets a batch input
//! price: a row without one discounts every input kind, bills audio at the batch text rate, and bills a cache read
//! it has no price for at zero, while a row with one keeps its online cache prices and discounts only audio. Output
//! is always discounted
//!
//! A row priced in prompt bands, a call with a residency, FedRAMP, or Vertex AI location, a row the caller
//! resolved, and a reported cost answer `NotPorted`

use crate::metered;
use crate::money::{UnitPrice, Usd};
use crate::price::{
    CacheReadMode, CacheTtl, Channel, InputUnit, Meter, OutputUnit, Price, Prices, TokenKind, When,
};
use crate::priced::{Line, Quantity, Side};
use crate::query::{Kind, PriceSource, TokensQuery};
use crate::receipt::{PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowPrices, RowSource};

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

/// The prices one batch line reads off a row with no prompt bands
struct Rates<'a> {
    prices: &'a Prices,
    sets_input: bool,
}

impl Rates<'_> {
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
        self.discounted(&Meter::TEXT_INPUT)
    }

    fn audio(&self) -> Option<UnitPrice> {
        self.listed(&AUDIO_INPUT).or_else(|| {
            self.online(&AUDIO_INPUT)?;
            if self.sets_input {
                self.discounted(&AUDIO_INPUT)
            } else {
                self.input()
            }
        })
    }

    fn batch_cache_read(&self) -> Option<UnitPrice> {
        self.input_kind(&Meter::CACHE_READ).or_else(|| {
            (!self.sets_input && self.online(&Meter::TEXT_INPUT).is_some()).then_some(ZERO)
        })
    }

    fn cache_read(&self) -> Option<UnitPrice> {
        self.batch_cache_read()
            .or_else(|| self.online(&Meter::CACHE_READ))
    }

    fn cached_modality(&self, meter: &Meter) -> Option<UnitPrice> {
        self.input_kind(meter)
            .or_else(|| self.batch_cache_read())
            .or_else(|| self.online(meter))
            .or_else(|| self.cache_read())
    }
}

fn has_bands(prices: &Prices) -> bool {
    prices
        .iter()
        .any(|(price, _)| price.when.band != When::default().band)
}

pub(crate) fn price<S: RowSource>(source: &S, query: &TokensQuery) -> PriceOutcome {
    let header = &query.header;
    let basis = &header.basis;
    if header.reported.is_some()
        || header.source != PriceSource::Catalog
        || basis.data_residency.is_some()
        || basis.vertex_location.is_some()
    {
        return Unpriced::NotPorted(Kind::BatchLine).into();
    }
    let found = header.candidates.iter().find_map(|candidate| {
        let at = source.resolve(candidate)?;
        Some((candidate, source.row(&at)?, at))
    });
    let Some((candidate, row, at)) = found else {
        return Unpriced::NoRow {
            tried: header.candidates.clone(),
        }
        .into();
    };
    let RowPrices::Flat(prices) = row.prices() else {
        return Unpriced::NotPorted(Kind::BatchLine).into();
    };
    if has_bands(prices) {
        return Unpriced::NotPorted(Kind::BatchLine).into();
    }
    let rates = Rates {
        prices,
        sets_input: prices
            .get(&Price {
                meter: Meter::TEXT_INPUT,
                channel: Channel::Batch,
                when: When::default(),
            })
            .is_some(),
    };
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
    metered::settled(
        source,
        header,
        Receipt {
            candidate: Some(candidate.clone()),
            row: Some(at),
            prompt: side(Side::Prompt),
            completion: side(Side::Completion),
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
    let cached_audio = rates.cached_modality(&AUDIO_CACHE_READ);
    let cached_image = rates.cached_modality(&IMAGE_CACHE_READ);
    let write = rates.input_kind(&Meter::CACHE_WRITE);
    let hour_write = rates.listed(&HOUR_WRITE);
    let twelve_hour_write = rates.listed(&TWELVE_HOUR_WRITE);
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
    let text = rates.discounted(&Meter::TEXT_OUTPUT).unwrap_or(ZERO);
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

    #[rstest]
    fn a_call_with_a_residency_is_not_ported() {
        let source = TestSource::with_row("m", text_row(1.0, 2.0));
        let mut query = tokens_query(Provider::Other("openai".into()), "m", usage(10, 10));
        query.header.basis.data_residency = Some(crate::query::DataResidency::Eu);
        assert_eq!(
            price(&source, &query),
            Unpriced::NotPorted(Kind::BatchLine).into()
        );
    }
}
