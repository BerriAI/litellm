//! The meters of a realtime session that are not tokens, from Python's `handle_realtime_stream_cost_calculation`:
//! voice and audio seconds, xAI text messages, and ElevenLabs characters. Each meter bills at the first candidate
//! row that lists its price, so one session may read its seconds off one row and its characters off another. A
//! meter no row prices is free
//!
//! The caller reads the counts off the session's events. The session's token usage is a `Tokens` query of its own,
//! The transcription and translation add-ons bill the same way: translated seconds at the output second price,
//! and a transcribed clip's audio, text and output tokens at the first row that lists each price

use std::time::Duration;

use crate::metered;
use crate::money::Usd;
use crate::price::{InputUnit, Meter, OutputUnit, Price, TokenKind, When};
use crate::priced::{Line, Quantity, Side};
use crate::query::{Header, Kind, PriceSource};
use crate::receipt::{PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowSource};

const SECOND: Meter = Meter::Input(InputUnit::Second);
const TEXT_MESSAGE: Meter = Meter::Input(InputUnit::TextMessage);
const CHARACTER: Meter = Meter::Input(InputUnit::Character);
const OUTPUT_SECOND: Meter = Meter::Output(OutputUnit::Second(None));
const AUDIO_TOKEN: Meter = Meter::Input(InputUnit::Token(TokenKind::Audio));

/// The tokens one transcribed clip reports
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct TranscribedTokens {
    /// Billed at a row's audio token price, else at that row's text input price
    pub audio: u64,
    pub text: u64,
    pub output: u64,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct SessionQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// Seconds a live voice session reported, or its wall clock while it is still open
    #[cfg_attr(feature = "serde", serde(default))]
    pub voice: Duration,
    /// Audio seconds a provider bills by session time or by audio sent and received
    #[cfg_attr(feature = "serde", serde(default))]
    pub audio: Duration,
    #[cfg_attr(feature = "serde", serde(default))]
    pub text_messages: u64,
    /// Characters of speech the session synthesized
    #[cfg_attr(feature = "serde", serde(default))]
    pub characters: u64,
    /// Seconds of speech a translation session produced
    #[cfg_attr(feature = "serde", serde(default))]
    pub translated: Duration,
    /// Tokens of a clip a transcription session transcribed
    #[cfg_attr(feature = "serde", serde(default))]
    pub transcribed: TranscribedTokens,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &SessionQuery) -> PriceOutcome {
    let header = &query.header;
    if header.reported.is_some() || header.source != PriceSource::Catalog {
        return Unpriced::NotPorted(Kind::Session).into();
    }
    let rate = |meter: &Meter| {
        header.candidates.iter().find_map(|candidate| {
            let row = source.row(&source.resolve(candidate)?)?;
            row.prices()
                .flat()
                .get(&Price::online(meter.clone(), When::default()))
        })
    };
    // a row with no audio token price bills audio tokens at its own text price before a later row is read
    let audio_rate = || {
        header.candidates.iter().find_map(|candidate| {
            let flat = source.row(&source.resolve(candidate)?)?.prices().flat();
            flat.get(&Price::online(AUDIO_TOKEN, When::default()))
                .or_else(|| flat.get(&Price::online(Meter::TEXT_INPUT, When::default())))
        })
    };
    let tokens = &query.transcribed;
    let lines: Vec<Line> = [
        (SECOND, Quantity::Duration(query.voice), Side::Prompt),
        (SECOND, Quantity::Duration(query.audio), Side::Prompt),
        (
            TEXT_MESSAGE,
            Quantity::Count(query.text_messages),
            Side::Prompt,
        ),
        (CHARACTER, Quantity::Count(query.characters), Side::Prompt),
        (
            OUTPUT_SECOND,
            Quantity::Duration(query.translated),
            Side::Completion,
        ),
        (AUDIO_TOKEN, Quantity::Count(tokens.audio), Side::Prompt),
        (
            Meter::TEXT_INPUT,
            Quantity::Count(tokens.text),
            Side::Prompt,
        ),
        (
            Meter::TEXT_OUTPUT,
            Quantity::Count(tokens.output),
            Side::Completion,
        ),
    ]
    .into_iter()
    .filter_map(|(meter, quantity, side)| {
        let unit_price = if meter == AUDIO_TOKEN {
            audio_rate()
        } else {
            rate(&meter)
        }?;
        Some(Line {
            meter,
            quantity,
            unit_price,
            amount: unit_price * quantity,
            fallback_from: None,
            side,
        })
    })
    .collect();
    metered::settled(
        source,
        header,
        Receipt {
            additional: lines
                .iter()
                .fold(Usd::ZERO, |total, line| total + line.amount),
            lines,
            ..metered::empty(header)
        },
    )
    .into()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::query::Provider;
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn session(models: &[&str]) -> SessionQuery {
        SessionQuery {
            header: header(
                models
                    .iter()
                    .map(|model| candidate(Provider::Other("xai".into()), model))
                    .collect(),
            ),
            voice: Duration::ZERO,
            audio: Duration::ZERO,
            text_messages: 0,
            characters: 0,
            translated: Duration::ZERO,
            transcribed: TranscribedTokens::default(),
        }
    }

    fn source() -> TestSource {
        TestSource::with_row("seconds", unit_row(&[(SECOND, 0.5)]))
            .and_row("messages", unit_row(&[(TEXT_MESSAGE, 0.25), (SECOND, 8.0)]))
            .and_row("characters", unit_row(&[(CHARACTER, 0.125)]))
            .and_row(
                "translation",
                unit_row(&[(SECOND, 0.5), (OUTPUT_SECOND, 2.0)]),
            )
            .and_row(
                "text_only",
                unit_row(&[(Meter::TEXT_INPUT, 1.0), (Meter::TEXT_OUTPUT, 4.0)]),
            )
            .and_row(
                "audio",
                unit_row(&[(AUDIO_TOKEN, 8.0), (Meter::TEXT_INPUT, 16.0)]),
            )
    }

    #[rstest]
    #[case::voice_seconds(SessionQuery { voice: Duration::from_secs(10), ..session(&["seconds"]) }, 5.0)]
    #[case::voice_and_audio_seconds_both_bill(
        SessionQuery { voice: Duration::from_secs(10), audio: Duration::from_secs(4), ..session(&["seconds"]) },
        7.0
    )]
    #[case::text_messages(SessionQuery { text_messages: 3, ..session(&["messages"]) }, 0.75)]
    #[case::characters(SessionQuery { characters: 16, ..session(&["characters"]) }, 2.0)]
    #[case::each_meter_reads_the_first_row_that_prices_it(
        SessionQuery {
            audio: Duration::from_secs(2),
            text_messages: 4,
            characters: 8,
            ..session(&["characters", "seconds", "messages"])
        },
        3.0
    )]
    #[case::translation_bills_heard_and_spoken_seconds(
        SessionQuery {
            audio: Duration::from_secs(4),
            translated: Duration::from_secs(3),
            ..session(&["translation"])
        },
        8.0
    )]
    #[case::transcribed_tokens_bill_audio_text_and_output(
        SessionQuery {
            transcribed: TranscribedTokens { audio: 1, text: 2, output: 3 },
            ..session(&["audio", "text_only"])
        },
        52.0
    )]
    #[case::audio_tokens_bill_at_the_text_price_of_the_first_row_without_an_audio_price(
        SessionQuery {
            transcribed: TranscribedTokens { audio: 5, text: 0, output: 0 },
            ..session(&["text_only", "audio"])
        },
        5.0
    )]
    #[case::a_meter_no_row_prices_is_free(SessionQuery { characters: 16, ..session(&["seconds"]) }, 0.0)]
    #[case::a_session_with_no_row_is_free(SessionQuery { characters: 16, ..session(&["missing"]) }, 0.0)]
    fn a_session_bills_each_meter_at_the_first_row_that_prices_it(
        #[case] query: SessionQuery,
        #[case] expected: f64,
    ) {
        assert_eq!(total_of(price(&source(), &query)), expected);
    }
}
