//! The meters of a realtime session that are not tokens, from Python's `handle_realtime_stream_cost_calculation`:
//! voice and audio seconds, xAI text messages, and ElevenLabs characters. Each meter bills at the first candidate
//! row that lists its price, so one session may read its seconds off one row and its characters off another. A
//! meter no row prices is free
//!
//! The caller reads the counts off the session's events. The session's token usage is a `Tokens` query of its own,
//! The transcription and translation add-ons bill the same way: translated seconds at the output second price,
//! and a transcribed clip's audio, text and output tokens at the first row that lists each price

use crate::metered;
use crate::money::UnitPrice;
use crate::money::Usd;
use crate::price::{InputUnit, Meter, OutputUnit, Price, TokenKind, When};
use crate::priced::{Line, Quantity, Seconds, Side};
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
    pub audio: Units,
    pub text: Units,
    pub output: Units,
}

/// A count a session event reported, which a provider may write as a fraction
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(transparent))]
pub struct Units(pub f64);

impl Units {
    /// The units a rate bills: nothing for a count below zero or one that is not a number
    fn billed(self) -> Quantity {
        Seconds(self.0).billed()
    }
}

/// The price of each meter as the caller resolved it for this session, off a deployment's own prices laid over
/// its cost map row. They bill instead of any row here, and a price below zero or not a number bills nothing
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct ResolvedSessionRates {
    pub second: Option<f64>,
    pub text_message: Option<f64>,
    pub character: Option<f64>,
    pub output_second: Option<f64>,
    pub audio_token: Option<f64>,
    pub text_input: Option<f64>,
    pub text_output: Option<f64>,
}

impl ResolvedSessionRates {
    fn rate(&self, meter: &Meter) -> Option<UnitPrice> {
        let stated = if *meter == SECOND {
            self.second
        } else if *meter == TEXT_MESSAGE {
            self.text_message
        } else if *meter == CHARACTER {
            self.character
        } else if *meter == OUTPUT_SECOND {
            self.output_second
        } else if *meter == AUDIO_TOKEN {
            self.audio_token
        } else if *meter == Meter::TEXT_INPUT {
            self.text_input
        } else if *meter == Meter::TEXT_OUTPUT {
            self.text_output
        } else {
            None
        };
        stated.and_then(UnitPrice::new)
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct SessionQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// Seconds a live voice session reported, or its wall clock while it is still open
    #[cfg_attr(feature = "serde", serde(default))]
    pub voice: Seconds,
    /// Audio seconds a provider bills by session time or by audio sent and received
    #[cfg_attr(feature = "serde", serde(default))]
    pub audio: Seconds,
    #[cfg_attr(feature = "serde", serde(default))]
    pub text_messages: Units,
    /// Characters of speech the session synthesized
    #[cfg_attr(feature = "serde", serde(default))]
    pub characters: Units,
    /// Seconds of speech a translation session produced
    #[cfg_attr(feature = "serde", serde(default))]
    pub translated: Seconds,
    /// Tokens of a clip a transcription session transcribed
    #[cfg_attr(feature = "serde", serde(default))]
    pub transcribed: TranscribedTokens,
    #[cfg_attr(feature = "serde", serde(default))]
    pub resolved: Option<ResolvedSessionRates>,
}

#[cfg(test)]
impl SessionQuery {
    /// A session that has metered nothing yet
    pub(crate) fn metering(header: Header) -> Self {
        Self {
            header,
            voice: Seconds(0.0),
            audio: Seconds(0.0),
            text_messages: Units(0.0),
            characters: Units(0.0),
            translated: Seconds(0.0),
            transcribed: TranscribedTokens::default(),
            resolved: None,
        }
    }
}

pub(crate) fn price<S: RowSource>(source: &S, query: &SessionQuery) -> PriceOutcome {
    let header = &query.header;
    if header.reported.is_some() || header.source != PriceSource::Catalog {
        return Unpriced::NotPorted(Kind::Session).into();
    }
    let rate = |meter: &Meter| {
        if let Some(resolved) = &query.resolved {
            return resolved.rate(meter);
        }
        header.candidates.iter().find_map(|candidate| {
            let row = source.row(&source.resolve(candidate)?)?;
            row.prices()
                .flat()
                .get(&Price::online(meter.clone(), When::default()))
        })
    };
    // a row with no audio token price bills audio tokens at its own text price before a later row is read
    let audio_rate = || {
        if let Some(resolved) = &query.resolved {
            return resolved.rate(&AUDIO_TOKEN);
        }
        header.candidates.iter().find_map(|candidate| {
            let flat = source.row(&source.resolve(candidate)?)?.prices().flat();
            flat.get(&Price::online(AUDIO_TOKEN, When::default()))
                .or_else(|| flat.get(&Price::online(Meter::TEXT_INPUT, When::default())))
        })
    };
    let tokens = &query.transcribed;
    let lines: Vec<Line> = [
        (SECOND, query.voice.billed(), Side::Prompt),
        (SECOND, query.audio.billed(), Side::Prompt),
        (TEXT_MESSAGE, query.text_messages.billed(), Side::Prompt),
        (CHARACTER, query.characters.billed(), Side::Prompt),
        (OUTPUT_SECOND, query.translated.billed(), Side::Completion),
        (AUDIO_TOKEN, tokens.audio.billed(), Side::Prompt),
        (Meter::TEXT_INPUT, tokens.text.billed(), Side::Prompt),
        (Meter::TEXT_OUTPUT, tokens.output.billed(), Side::Completion),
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
        SessionQuery::metering(header(
            models
                .iter()
                .map(|model| candidate(Provider::Other("xai".into()), model))
                .collect(),
        ))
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
    #[case::voice_seconds(SessionQuery { voice: Seconds(10.0), ..session(&["seconds"]) }, 5.0)]
    #[case::voice_and_audio_seconds_both_bill(
        SessionQuery { voice: Seconds(10.0), audio: Seconds(4.0), ..session(&["seconds"]) },
        7.0
    )]
    #[case::text_messages(SessionQuery { text_messages: Units(3.0), ..session(&["messages"]) }, 0.75)]
    #[case::characters(SessionQuery { characters: Units(16.0), ..session(&["characters"]) }, 2.0)]
    #[case::each_meter_reads_the_first_row_that_prices_it(
        SessionQuery {
            audio: Seconds(2.0),
            text_messages: Units(4.0),
            characters: Units(8.0),
            ..session(&["characters", "seconds", "messages"])
        },
        3.0
    )]
    #[case::translation_bills_heard_and_spoken_seconds(
        SessionQuery {
            audio: Seconds(4.0),
            translated: Seconds(3.0),
            ..session(&["translation"])
        },
        8.0
    )]
    #[case::transcribed_tokens_bill_audio_text_and_output(
        SessionQuery {
            transcribed: TranscribedTokens { audio: Units(1.0), text: Units(2.0), output: Units(3.0) },
            ..session(&["audio", "text_only"])
        },
        52.0
    )]
    #[case::audio_tokens_bill_at_the_text_price_of_the_first_row_without_an_audio_price(
        SessionQuery {
            transcribed: TranscribedTokens { audio: Units(5.0), text: Units(0.0), output: Units(0.0) },
            ..session(&["text_only", "audio"])
        },
        5.0
    )]
    #[case::a_fraction_of_a_second_and_of_a_token_bills(
        SessionQuery {
            voice: Seconds(0.5),
            transcribed: TranscribedTokens { audio: Units(0.0), text: Units(0.5), output: Units(0.0) },
            ..session(&["seconds", "text_only"])
        },
        0.75
    )]
    #[case::a_length_below_zero_bills_nothing(SessionQuery { voice: Seconds(-10.0), ..session(&["seconds"]) }, 0.0)]
    #[case::a_count_that_is_not_a_number_bills_nothing(
        SessionQuery { characters: Units(f64::NAN), ..session(&["characters"]) },
        0.0
    )]
    #[case::resolved_rates_bill_instead_of_the_rows(
        SessionQuery {
            voice: Seconds(10.0),
            characters: Units(16.0),
            resolved: Some(ResolvedSessionRates { second: Some(2.0), ..ResolvedSessionRates::default() }),
            ..session(&["seconds", "characters"])
        },
        20.0
    )]
    #[case::a_resolved_rate_below_zero_bills_nothing(
        SessionQuery {
            voice: Seconds(10.0),
            resolved: Some(ResolvedSessionRates { second: Some(-2.0), ..ResolvedSessionRates::default() }),
            ..session(&["seconds"])
        },
        0.0
    )]
    #[case::a_meter_no_row_prices_is_free(SessionQuery { characters: Units(16.0), ..session(&["seconds"]) }, 0.0)]
    #[case::a_session_with_no_row_is_free(SessionQuery { characters: Units(16.0), ..session(&["missing"]) }, 0.0)]
    fn a_session_bills_each_meter_at_the_first_row_that_prices_it(
        #[case] query: SessionQuery,
        #[case] expected: f64,
    ) {
        assert_eq!(total_of(price(&source(), &query)), expected);
    }
}
