//! The `speech` kind, a port of the character branch of `speech_cost` (`litellm/cost/speech/calculator.py`): a
//! text-to-speech call bills the characters of its input at the row's character rate. A row priced per token, and
//! the Vertex AI Lyria per-generation price, answer `NotPorted`

use crate::metered::{self, Billed, Charge};
use crate::price::{InputUnit, Meter};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

const CHARACTER: Meter = Meter::Input(InputUnit::Character);

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct SpeechQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// Characters the provider billed, or the caller's count of the input text
    pub prompt_characters: u64,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &SpeechQuery) -> PriceOutcome {
    metered::price(source, &query.header, Kind::Speech, |_, quote| {
        if quote.rate(&CHARACTER).is_none() {
            return Billed::NotPorted;
        }
        Billed::Charges(vec![Charge::prompt(
            CHARACTER,
            Quantity::Count(query.prompt_characters),
        )])
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{CHARACTER, SpeechQuery, price};
    use crate::price::Meter;
    use crate::query::{Kind, Provider};
    use crate::receipt::{PriceOutcome, Unpriced};
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn tts(characters: u64) -> SpeechQuery {
        SpeechQuery {
            header: header(vec![candidate(Provider::Other("openai".into()), "tts-1")]),
            prompt_characters: characters,
        }
    }

    #[rstest]
    #[case::empty_input(0, 0.0)]
    #[case::each_character_bills(8, 2.0)]
    fn bills_the_input_characters(#[case] characters: u64, #[case] expected: f64) {
        let source = TestSource::with_row("tts-1", unit_row(&[(CHARACTER, 0.25)]));
        assert_eq!(total_of(price(&source, &tts(characters))), expected);
    }

    #[rstest]
    fn a_token_priced_row_is_left_to_the_caller() {
        let source = TestSource::with_row("tts-1", unit_row(&[(Meter::TEXT_INPUT, 0.25)]));
        assert_eq!(
            price(&source, &tts(8)),
            PriceOutcome::Unpriced(Unpriced::NotPorted(Kind::Speech))
        );
    }
}
