//! The `transcription` kind, a port of the per-second branch of `calculate_transcription_cost`
//! (`litellm/cost/transcription/calculator.py`) and `openai_cost_per_second`: the billed audio time at the row's
//! input and output per-second rates, plus each add-on model's input rate over the same time. A response that
//! reports tokens on a row that prices them bills as tokens, which answers `NotPorted` here

use std::time::Duration;

use crate::metered::{self, Billed, Charge};
use crate::price::{InputUnit, Meter, OutputUnit};
use crate::priced::Quantity;
use crate::query::{Candidate, Header, Kind};
use crate::receipt::{PriceOutcome, Receipt};
use crate::row::RowSource;

const INPUT_SECOND: Meter = Meter::Input(InputUnit::Second);
const OUTPUT_SECOND: Meter = Meter::Output(OutputUnit::Second(None));

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct TranscriptionQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// The audio time the provider billed, else the measured file length, zero when neither is known
    pub duration: Duration,
    /// Whether the response usage reports prompt, completion, audio or text tokens
    #[cfg_attr(feature = "serde", serde(default))]
    pub reports_tokens: bool,
    /// Add-on models billed over the same audio time, such as diarization. One without a row is skipped
    #[cfg_attr(feature = "serde", serde(default))]
    pub addons: Vec<Candidate>,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &TranscriptionQuery) -> PriceOutcome {
    let priced = metered::price(source, &query.header, Kind::Transcription, |_, quote| {
        let seconds = quote.rate(&INPUT_SECOND).is_some() || quote.rate(&OUTPUT_SECOND).is_some();
        let tokens = quote.rate(&Meter::TEXT_INPUT).is_some();
        if query.reports_tokens && (tokens || !seconds) {
            return Billed::NotPorted;
        }
        Billed::Charges(vec![
            Charge::prompt(INPUT_SECOND, Quantity::Duration(query.duration)),
            Charge::completion(OUTPUT_SECOND, Quantity::Duration(query.duration)),
        ])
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
            let rate = crate::row::LoweredRow::prices(row)
                .flat()
                .quote(&call, 0)
                .rate(&INPUT_SECOND)?;
            Some(rate.unit_price * Quantity::Duration(query.duration))
        })
        .fold(crate::money::Usd::ZERO, |total, amount| total + amount);
    metered::settled(
        source,
        &query.header,
        Receipt {
            additional: addons,
            ..*receipt
        },
    )
    .into()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rstest::rstest;

    use super::{INPUT_SECOND, OUTPUT_SECOND, TranscriptionQuery, price};
    use crate::price::Meter;
    use crate::query::{Kind, Provider};
    use crate::receipt::{PriceOutcome, Unpriced};
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn openai(model: &str) -> crate::query::Candidate {
        candidate(Provider::Other("openai".into()), model)
    }

    fn whisper(seconds: u64, reports_tokens: bool) -> TranscriptionQuery {
        TranscriptionQuery {
            header: header(vec![openai("whisper-1")]),
            duration: Duration::from_secs(seconds),
            reports_tokens,
            addons: Vec::new(),
        }
    }

    #[rstest]
    #[case::input_seconds(&[(INPUT_SECOND, 0.25)], 8, 2.0)]
    #[case::output_seconds(&[(OUTPUT_SECOND, 0.5)], 8, 4.0)]
    #[case::both_sides(&[(INPUT_SECOND, 0.25), (OUTPUT_SECOND, 0.5)], 8, 6.0)]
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
    fn reported_tokens_on_a_token_priced_row_are_left_to_the_caller() {
        let source = TestSource::with_row(
            "whisper-1",
            unit_row(&[(Meter::TEXT_INPUT, 0.5), (INPUT_SECOND, 0.25)]),
        );
        assert_eq!(
            price(&source, &whisper(8, true)),
            PriceOutcome::Unpriced(Unpriced::NotPorted(Kind::Transcription))
        );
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
