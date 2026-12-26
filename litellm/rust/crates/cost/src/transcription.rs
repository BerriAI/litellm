//! The `transcription` kind, a port of the per-second branch of `calculate_transcription_cost`
//! (`litellm/cost/transcription/calculator.py`) and `cost_per_second`: the billed audio time at one rate, the row's
//! output per-second rate when it is positive and its input rate otherwise, plus each add-on model's rate over the
//! same time. A response that
//! reports tokens bills them with `generic_cost_per_token` unless its row prices seconds and no tokens

use crate::metered::{self, Billed, Charge};
use crate::money::Usd;
use crate::price::{InputUnit, Meter, OutputUnit, TokenKind};
use crate::priced::{Quantity, Seconds};
use crate::query::{Candidate, Header, Kind, TokenUsage, TokensQuery};
use crate::receipt::{PriceOutcome, Receipt};
use crate::row::RowSource;
use crate::tokens;

const INPUT_SECOND: Meter = Meter::Input(InputUnit::Second);
const OUTPUT_SECOND: Meter = Meter::Output(OutputUnit::Second(None));

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct TranscriptionQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// The audio time the provider billed, else the measured file length, zero when neither is known
    pub duration: Seconds,
    /// Whether the response usage reports prompt, completion, audio or text tokens
    #[cfg_attr(feature = "serde", serde(default))]
    pub reports_tokens: bool,
    /// The reported tokens, billed when the row prices tokens or does not price seconds
    #[cfg_attr(feature = "serde", serde(default))]
    pub usage: TokenUsage,
    /// Add-on models billed over the same audio time, such as diarization. One without a row is skipped
    #[cfg_attr(feature = "serde", serde(default))]
    pub addons: Vec<Candidate>,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &TranscriptionQuery) -> PriceOutcome {
    if query.reports_tokens && bills_tokens(source, &query.header) {
        return tokens::price_generic_usage(
            source,
            &TokensQuery {
                header: query.header.clone(),
                usage: query.usage.clone(),
                requested_model: None,
                model_router_fee: None,
            },
            Kind::Transcription,
        );
    }
    let priced = metered::price(source, &query.header, Kind::Transcription, |_, quote| {
        let output = quote
            .rate(&OUTPUT_SECOND)
            .is_some_and(|rate| rate.unit_price * Quantity::Count(1) > Usd::ZERO);
        Billed::Charges(vec![if output {
            Charge::completion(OUTPUT_SECOND, query.duration.billed())
        } else {
            Charge::prompt(INPUT_SECOND, query.duration.billed())
        }])
    });
    let PriceOutcome::Priced(receipt) = priced else {
        return priced;
    };
    if query.addons.is_empty() {
        return PriceOutcome::Priced(receipt);
    }
    let addons = query
        .addons
        .iter()
        .filter_map(|addon| {
            let row = source.row(&source.resolve(addon)?)?;
            let call = metered::call_of(&query.header.basis);
            let prices = crate::row::LoweredRow::prices(row).flat();
            let quote = prices.quote(&call, 0);
            let billed_as_output = quote
                .rate(&OUTPUT_SECOND)
                .is_some_and(|rate| rate.unit_price * Quantity::Count(1) > Usd::ZERO);
            let rate = quote.rate(&INPUT_SECOND).filter(|_| !billed_as_output)?;
            Some(rate.unit_price * query.duration.billed())
        })
        .fold(Usd::ZERO, |total, amount| total + amount);
    metered::settled(
        source,
        &query.header,
        Receipt {
            // the add-ons are billed on the prompt side, where spend tracking reads them
            prompt: receipt.prompt + addons,
            ..*receipt
        },
    )
    .into()
}

/// `transcription_uses_token_pricing`: the first row found prices a token, or prices no second
fn bills_tokens<S: RowSource>(source: &S, header: &Header) -> bool {
    header
        .candidates
        .iter()
        .find_map(|candidate| source.row(&source.resolve(candidate)?))
        .is_some_and(|row| {
            let call = metered::call_of(&header.basis);
            let prices = crate::row::LoweredRow::prices(row).flat();
            let quote = prices.quote(&call, 0);
            let listed = |meters: &[Meter]| meters.iter().any(|meter| quote.rate(meter).is_some());
            listed(&[
                Meter::TEXT_INPUT,
                Meter::TEXT_OUTPUT,
                Meter::Input(InputUnit::Token(TokenKind::Audio)),
                Meter::Output(OutputUnit::Token(TokenKind::Audio)),
            ]) || !listed(&[INPUT_SECOND, OUTPUT_SECOND])
        })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{INPUT_SECOND, OUTPUT_SECOND, TranscriptionQuery, price};
    use crate::price::Meter;
    use crate::priced::Seconds;
    use crate::query::Provider;
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn openai(model: &str) -> crate::query::Candidate {
        candidate(Provider::Other("openai".into()), model)
    }

    fn whisper(seconds: u64, reports_tokens: bool) -> TranscriptionQuery {
        TranscriptionQuery {
            header: header(vec![openai("whisper-1")]),
            duration: Seconds(seconds as f64),
            reports_tokens,
            usage: crate::query::TokenUsage::default(),
            addons: Vec::new(),
        }
    }

    #[rstest]
    #[case::input_seconds(&[(INPUT_SECOND, 0.25)], 8, 2.0)]
    #[case::output_seconds(&[(OUTPUT_SECOND, 0.5)], 8, 4.0)]
    #[case::a_row_with_both_rates_bills_the_output_rate_once(&[(INPUT_SECOND, 0.25), (OUTPUT_SECOND, 0.5)], 8, 4.0)]
    #[case::a_zero_output_rate_bills_the_input_rate(&[(INPUT_SECOND, 0.25), (OUTPUT_SECOND, 0.0)], 8, 2.0)]
    #[case::unknown_length_is_free(&[(INPUT_SECOND, 0.25)], 0, 0.0)]
    fn bills_the_audio_time(
        #[case] rates: &[(Meter, f64)],
        #[case] seconds: u64,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("whisper-1", unit_row(rates));
        assert_eq!(total_of(price(&source, &whisper(seconds, false))), expected);
    }

    #[rstest]
    fn reported_tokens_on_a_second_priced_row_still_bill_seconds() {
        let source = TestSource::with_row("whisper-1", unit_row(&[(INPUT_SECOND, 0.25)]));
        assert_eq!(total_of(price(&source, &whisper(8, true))), 2.0);
    }

    #[rstest]
    #[case::a_row_with_token_and_second_prices(&[(Meter::TEXT_INPUT, 0.5), (INPUT_SECOND, 0.25)])]
    #[case::a_row_with_no_second_price(&[(Meter::TEXT_INPUT, 0.5)])]
    fn reported_tokens_bill_as_tokens(#[case] rates: &[(Meter, f64)]) {
        let source = TestSource::with_row("whisper-1", unit_row(rates));
        let query = TranscriptionQuery {
            usage: crate::testing::usage(6, 0),
            ..whisper(8, true)
        };
        assert_eq!(total_of(price(&source, &query)), 3.0);
    }

    #[rstest]
    fn addon_models_bill_the_same_audio_time_and_unknown_ones_are_skipped() {
        let source = TestSource::with_row("whisper-1", unit_row(&[(INPUT_SECOND, 0.25)]))
            .and_row("diarize", unit_row(&[(INPUT_SECOND, 0.5)]));
        let query = TranscriptionQuery {
            addons: vec![openai("diarize"), openai("not-in-the-map")],
            ..whisper(8, false)
        };
        assert_eq!(total_of(price(&source, &query)), 6.0);
    }
}
