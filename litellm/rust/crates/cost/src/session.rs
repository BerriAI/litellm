//! The meters of a realtime session that are not tokens, from Python's `handle_realtime_stream_cost_calculation`:
//! voice and audio seconds, xAI text messages, and ElevenLabs characters. Each meter bills at the first candidate
//! row that lists its price, so one session may read its seconds off one row and its characters off another. A
//! meter no row prices is free
//!
//! The caller reads the counts off the session's events. The session's token usage is a `Tokens` query of its own,
//! and the transcription and translation add-ons are still priced by Python

use std::time::Duration;

use crate::metered;
use crate::money::Usd;
use crate::price::{InputUnit, Meter, Price, When};
use crate::priced::{Line, Quantity, Side};
use crate::query::{Header, Kind, PriceSource};
use crate::receipt::{PriceOutcome, Receipt, Unpriced};
use crate::row::{LoweredRow, RowSource};

const SECOND: Meter = Meter::Input(InputUnit::Second);
const TEXT_MESSAGE: Meter = Meter::Input(InputUnit::TextMessage);
const CHARACTER: Meter = Meter::Input(InputUnit::Character);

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
    let lines: Vec<Line> = [
        (SECOND, Quantity::Duration(query.voice)),
        (SECOND, Quantity::Duration(query.audio)),
        (TEXT_MESSAGE, Quantity::Count(query.text_messages)),
        (CHARACTER, Quantity::Count(query.characters)),
    ]
    .into_iter()
    .filter_map(|(meter, quantity)| {
        let unit_price = rate(&meter)?;
        Some(Line {
            meter,
            quantity,
            unit_price,
            amount: unit_price * quantity,
            fallback_from: None,
            side: Side::Prompt,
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
        }
    }

    fn source() -> TestSource {
        TestSource::with_row("seconds", unit_row(&[(SECOND, 0.5)]))
            .and_row("messages", unit_row(&[(TEXT_MESSAGE, 0.25), (SECOND, 8.0)]))
            .and_row("characters", unit_row(&[(CHARACTER, 0.125)]))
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
    #[case::a_meter_no_row_prices_is_free(SessionQuery { characters: 16, ..session(&["seconds"]) }, 0.0)]
    #[case::a_session_with_no_row_is_free(SessionQuery { characters: 16, ..session(&["missing"]) }, 0.0)]
    fn a_session_bills_each_meter_at_the_first_row_that_prices_it(
        #[case] query: SessionQuery,
        #[case] expected: f64,
    ) {
        assert_eq!(total_of(price(&source(), &query)), expected);
    }
}
