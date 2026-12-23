//! The `image` kind, a port of `default_image_cost_calculator` (`litellm/cost/shared/image_pricing.py`), the rule
//! image providers without a calculator of their own share. A row bills the first unit price it lists: per input
//! image, per output image, or per input pixel of the requested size. A row with none of them does not price, so
//! the next candidate is tried
//!
//! The providers under `litellm/cost/image/providers/` that bill each returned image have their rule here too.
//! AI/ML, CometAPI, and Recraft bill the row's output image price for every image the response holds, and a row
//! without that price is free. DashScope bills the same and adds the row's input image price for each input image
//! the provider billed, and a row without an output image price does not price. The providers that bill image
//! tokens, a resolution tier, or a reported cost are not ported, and the quality and size keyed row names are the
//! caller's candidate order

use crate::metered::{self, Billed, Charge};
use crate::price::{InputUnit, Meter, OutputUnit};
use crate::priced::Quantity;
use crate::query::{Header, Kind, PriceSource, Provider, TokenUsage, TokensQuery};
use crate::receipt::{PriceOutcome, Unpriced};
use crate::row::RowSource;
use crate::tokens;

const INPUT_IMAGE: Meter = Meter::Input(InputUnit::Image);
const OUTPUT_IMAGE: Meter = Meter::Output(OutputUnit::Image(None));
const INPUT_PIXEL: Meter = Meter::Input(InputUnit::Pixel);
/// The side of the square Python assumes when the request names no size
const DEFAULT_SIDE: u64 = 1024;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct ImageQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// `n` of the request, 1 when it names none
    #[cfg_attr(feature = "serde", serde(default))]
    pub images: Option<u64>,
    /// The requested size in pixels, `1024x1024` when the request names none
    #[cfg_attr(feature = "serde", serde(default))]
    pub size: Option<PixelSize>,
    /// How many images the response holds
    #[cfg_attr(feature = "serde", serde(default))]
    pub returned_images: u64,
    /// `billable_input_image_count` of the response's hidden params
    #[cfg_attr(feature = "serde", serde(default))]
    pub billable_input_images: u64,
    /// The token usage the response reports, for a provider that bills image tokens
    #[cfg_attr(feature = "serde", serde(default))]
    pub tokens: Option<ImageTokens>,
}

/// `shared/image_token_cost.py` `calculate_image_response_cost_from_usage`: the usage of an image response, with
/// the completion tokens the response did not itemize kept apart
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct ImageTokens {
    pub usage: TokenUsage,
    /// Completion tokens beyond the itemized text, image, audio, and reasoning counts
    #[cfg_attr(feature = "serde", serde(default))]
    pub unitemized_output: u64,
    /// The response named a text, image, or audio output count
    #[cfg_attr(feature = "serde", serde(default))]
    pub itemized: bool,
}

/// Which rule a provider's calculator applies
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    FirstListedUnit,
    /// Token usage when the response reports any, else every returned image
    TokensOrReturnedImages,
    ReturnedImages,
    ReturnedAndInputImages,
}

fn rule(header: &Header) -> Rule {
    match header
        .candidates
        .first()
        .map(|candidate| &candidate.provider)
    {
        Some(Provider::Other(name)) => match name.as_str() {
            "aiml" | "cometapi" | "recraft" => Rule::ReturnedImages,
            "dashscope" => Rule::ReturnedAndInputImages,
            "tencent" => Rule::TokensOrReturnedImages,
            _ => Rule::FirstListedUnit,
        },
        _ => Rule::FirstListedUnit,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct PixelSize {
    pub height: u64,
    pub width: u64,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &ImageQuery) -> PriceOutcome {
    let images = query.images.unwrap_or(1);
    let size = query.size.unwrap_or(PixelSize {
        height: DEFAULT_SIDE,
        width: DEFAULT_SIDE,
    });
    let rule = rule(&query.header);
    if rule == Rule::TokensOrReturnedImages {
        if query.header.source != PriceSource::Catalog {
            return Unpriced::NotPorted(Kind::Image).into();
        }
        if let Some(billed) = token_usage(query) {
            return tokens::price(
                source,
                &TokensQuery {
                    header: query.header.clone(),
                    usage: billed,
                    requested_model: None,
                },
            );
        }
    }
    metered::price(source, &query.header, Kind::Image, |_, quote| {
        let returned = Charge::completion(OUTPUT_IMAGE, Quantity::Count(query.returned_images));
        let lists_output = quote.rate(&OUTPUT_IMAGE).is_some();
        match rule {
            Rule::FirstListedUnit => {}
            Rule::ReturnedImages | Rule::TokensOrReturnedImages => {
                return Billed::Charges(lists_output.then_some(returned).into_iter().collect());
            }
            Rule::ReturnedAndInputImages if !lists_output => return Billed::NextCandidate,
            Rule::ReturnedAndInputImages => {
                let inputs = quote.rate(&INPUT_IMAGE).is_some().then(|| {
                    Charge::prompt(INPUT_IMAGE, Quantity::Count(query.billable_input_images))
                });
                return Billed::Charges(std::iter::once(returned).chain(inputs).collect());
            }
        }
        let charge = if quote.rate(&INPUT_IMAGE).is_some() {
            Charge::prompt(INPUT_IMAGE, Quantity::Count(images))
        } else if quote.rate(&OUTPUT_IMAGE).is_some() {
            Charge::completion(OUTPUT_IMAGE, Quantity::Count(images))
        } else if quote.rate(&INPUT_PIXEL).is_some() {
            Charge::prompt(
                INPUT_PIXEL,
                Quantity::Count(
                    size.height
                        .saturating_mul(size.width)
                        .saturating_mul(images),
                ),
            )
        } else {
            return Billed::NextCandidate;
        };
        Billed::Charges(vec![charge])
    })
}

/// The usage to bill by token. A catalog row always reads as pricing tokens, since `get_model_info` fills the
/// text rates it does not list with zero, so only a missing or all-zero usage falls back to the per-image price
fn token_usage(query: &ImageQuery) -> Option<TokenUsage> {
    let reported = query.tokens.as_ref()?;
    let output = reported.usage.completion_total() + reported.unitemized_output;
    if reported.usage.prompt_tokens == 0 && output == 0 {
        return None;
    }
    let as_images = !reported.itemized && query.returned_images > 0;
    let mut usage = reported.usage.clone();
    match as_images {
        true => usage.output.image += reported.unitemized_output,
        false => usage.output.text += reported.unitemized_output,
    }
    Some(usage)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{INPUT_IMAGE, INPUT_PIXEL, ImageQuery, OUTPUT_IMAGE, PixelSize, price};
    use crate::price::Meter;
    use crate::query::Provider;
    use crate::testing::{TestSource, candidate, header, total_of, unit_row};

    fn request(images: Option<u64>, size: Option<(u64, u64)>) -> ImageQuery {
        let provider = || Provider::Other("openai".into());
        ImageQuery {
            header: header(vec![
                candidate(provider(), "standard/1024-x-1024/dall-e-3"),
                candidate(provider(), "dall-e-3"),
            ]),
            images,
            size: size.map(|(height, width)| PixelSize { height, width }),
            returned_images: 0,
            billable_input_images: 0,
            tokens: None,
        }
    }

    fn returned(provider: &str, returned_images: u64, billable_input_images: u64) -> ImageQuery {
        ImageQuery {
            header: header(vec![
                candidate(Provider::Other(provider.into()), "unlisted"),
                candidate(Provider::Other(provider.into()), "flux"),
            ]),
            images: Some(9),
            size: None,
            returned_images,
            billable_input_images,
            tokens: None,
        }
    }

    #[rstest]
    #[case::aiml_bills_each_returned_image(&[(OUTPUT_IMAGE, 0.5)], returned("aiml", 3, 0), Some(1.5))]
    #[case::recraft_ignores_the_input_image_price(
        &[(INPUT_IMAGE, 4.0), (OUTPUT_IMAGE, 0.5)],
        returned("recraft", 2, 5),
        Some(1.0)
    )]
    #[case::cometapi_without_an_output_price_is_free(&[(INPUT_IMAGE, 4.0)], returned("cometapi", 2, 0), Some(0.0))]
    #[case::dashscope_adds_billed_input_images(
        &[(INPUT_IMAGE, 0.25), (OUTPUT_IMAGE, 0.5)],
        returned("dashscope", 2, 3),
        Some(1.75)
    )]
    #[case::dashscope_without_an_input_price(&[(OUTPUT_IMAGE, 0.5)], returned("dashscope", 2, 3), Some(1.0))]
    #[case::dashscope_without_an_output_price_does_not_price(&[(INPUT_IMAGE, 0.25)], returned("dashscope", 2, 3), None)]
    fn a_provider_that_bills_returned_images_reads_the_output_image_price(
        #[case] rates: &[(Meter, f64)],
        #[case] query: ImageQuery,
        #[case] expected: Option<f64>,
    ) {
        let source = TestSource::with_row("flux", unit_row(rates));
        let total = match price(&source, &query) {
            crate::receipt::PriceOutcome::Priced(receipt) => Some(receipt.total),
            crate::receipt::PriceOutcome::Unpriced(_) => None,
        };
        assert_eq!(total, expected);
    }

    #[rstest]
    #[case::one_image_by_default(&[(OUTPUT_IMAGE, 0.5)], request(None, None), 0.5)]
    #[case::each_output_image(&[(OUTPUT_IMAGE, 0.5)], request(Some(3), None), 1.5)]
    #[case::input_image_rate_is_read_first(&[(INPUT_IMAGE, 0.25), (OUTPUT_IMAGE, 0.5)], request(Some(2), None), 0.5)]
    #[case::pixels_of_the_default_square(&[(INPUT_PIXEL, 0.5)], request(None, None), 524_288.0)]
    #[case::pixels_of_each_image(&[(INPUT_PIXEL, 0.5)], request(Some(2), Some((2, 4))), 8.0)]
    fn bills_the_first_unit_price_the_row_lists(
        #[case] rates: &[(Meter, f64)],
        #[case] query: ImageQuery,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("dall-e-3", unit_row(rates));
        assert_eq!(total_of(price(&source, &query)), expected);
    }

    #[rstest]
    fn a_row_without_an_image_price_passes_to_the_next_candidate() {
        let source = TestSource::with_row(
            "standard/1024-x-1024/dall-e-3",
            unit_row(&[(Meter::TEXT_INPUT, 9.0)]),
        )
        .and_row("dall-e-3", unit_row(&[(OUTPUT_IMAGE, 0.5)]));
        assert_eq!(total_of(price(&source, &request(None, None))), 0.5);
    }
}
