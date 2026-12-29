//! The `speech` kind, a port of `speech_cost` (`litellm/cost/speech/calculator.py`): a text-to-speech call bills
//! the characters of its input at the row's character rate, or its reported tokens with `generic_cost_per_token`
//! when the row prices tokens and no character. A Vertex AI Lyria row bills one generation at its flat price per
//! output, read here off any Vertex AI row that lists one, where Python also checks the row's `vertex_ai_audio_api`

use crate::metered::{self, Billed, Charge};
use crate::price::{InputUnit, Meter, OutputUnit};
use crate::priced::Quantity;
use crate::query::{Header, Kind, PriceSource, Provider, TokenUsage, TokensQuery};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;
use crate::tokens;

const CHARACTER: Meter = Meter::Input(InputUnit::Character);
const GENERATION: Meter = Meter::Output(OutputUnit::Image(None));

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct SpeechQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// Characters the provider billed, or the caller's count of the input text. None when the caller has no count,
    /// which only a row priced per token bills without
    #[cfg_attr(feature = "serde", serde(default))]
    pub prompt_characters: Option<u64>,
    /// The reported tokens, billed when the row prices tokens and no character
    #[cfg_attr(feature = "serde", serde(default))]
    pub usage: TokenUsage,
}

/// What the first row found bills by
#[derive(Clone, Copy)]
enum Metric {
    Generation,
    Character,
    Token,
}

fn metric<S: RowSource>(source: &S, header: &Header) -> Option<Metric> {
    header.candidates.iter().find_map(|candidate| {
        let row = match &header.source {
            PriceSource::Row { row: at, .. } => source.row(at)?,
            _ => source.row(&source.resolve(candidate)?)?,
        };
        let call = metered::call_of(&header.basis);
        let prices = crate::row::LoweredRow::prices(row).flat();
        let quote = prices.quote(&call, 0);
        let listed = |meter: &Meter| quote.rate(meter).is_some();
        if candidate.provider == Provider::VertexAi && listed(&GENERATION) {
            Some(Metric::Generation)
        } else if listed(&CHARACTER) {
            Some(Metric::Character)
        } else if listed(&Meter::TEXT_INPUT) {
            Some(Metric::Token)
        } else {
            None
        }
    })
}

pub(crate) fn price<S: RowSource>(source: &S, query: &SpeechQuery) -> PriceOutcome {
    let metric = metric(source, &query.header);
    if matches!(metric, Some(Metric::Token)) {
        return tokens::price_generic_usage(
            source,
            &TokensQuery {
                header: query.header.clone(),
                usage: query.usage.clone(),
                requested_model: None,
                model_router_fee: None,
            },
            Kind::Speech,
        );
    }
    metered::price(source, &query.header, Kind::Speech, |_, _| match metric {
        Some(Metric::Generation) => {
            Billed::Charges(vec![Charge::completion(GENERATION, Quantity::Count(1))])
        }
        Some(Metric::Character) => match query.prompt_characters {
            Some(characters) => {
                Billed::Charges(vec![Charge::prompt(CHARACTER, Quantity::Count(characters))])
            }
            None => Billed::NextCandidate,
        },
        _ => Billed::NextCandidate,
    })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{CHARACTER, GENERATION, SpeechQuery, price};
    use crate::price::Meter;
    use crate::query::Provider;
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn tts(characters: u64) -> SpeechQuery {
        SpeechQuery {
            header: header(vec![candidate(Provider::Other("openai".into()), "tts-1")]),
            prompt_characters: Some(characters),
            usage: crate::testing::usage(6, 2),
        }
    }

    #[rstest]
    fn a_character_row_without_a_count_is_not_priced() {
        let source = TestSource::with_row("tts-1", unit_row(&[(CHARACTER, 0.25)]));
        let query = SpeechQuery {
            prompt_characters: None,
            ..tts(0)
        };
        assert!(matches!(
            price(&source, &query),
            crate::receipt::PriceOutcome::Unpriced(_)
        ));
    }

    #[rstest]
    #[case::empty_input(0, 0.0)]
    #[case::each_character_bills(8, 2.0)]
    fn bills_the_input_characters(#[case] characters: u64, #[case] expected: f64) {
        let source = TestSource::with_row("tts-1", unit_row(&[(CHARACTER, 0.25)]));
        assert_eq!(total_of(price(&source, &tts(characters))), expected);
    }

    #[rstest]
    fn a_token_priced_row_bills_the_reported_tokens() {
        let source = TestSource::with_row(
            "tts-1",
            unit_row(&[(Meter::TEXT_INPUT, 0.25), (Meter::TEXT_OUTPUT, 1.0)]),
        );
        assert_eq!(total_of(price(&source, &tts(8))), 3.5);
    }

    #[rstest]
    #[case::vertex_ai_bills_one_generation(Provider::VertexAi, 0.5)]
    #[case::another_provider_bills_characters(Provider::Other("openai".into()), 2.0)]
    fn a_flat_price_per_output_is_a_generation_only_on_vertex_ai(
        #[case] provider: Provider,
        #[case] expected: f64,
    ) {
        let source =
            TestSource::with_row("tts-1", unit_row(&[(CHARACTER, 0.25), (GENERATION, 0.5)]));
        let query = SpeechQuery {
            header: header(vec![candidate(provider, "tts-1")]),
            ..tts(8)
        };
        assert_eq!(total_of(price(&source, &query)), expected);
    }
}
