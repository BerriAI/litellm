//! The `image` kind, a port of `default_image_cost_calculator` (`litellm/cost/shared/image_pricing.py`), the rule
//! image providers without a calculator of their own share. A row bills the first unit price it lists: per input
//! image, per output image, or per input pixel of the requested size. A row with none of them does not price, so
//! the next candidate is tried. The per-provider calculators under `litellm/cost/image/providers/` and the
//! quality and size keyed row names are the caller's candidate order and are not ported

use crate::metered::{self, Billed, Charge};
use crate::price::{InputUnit, Meter, OutputUnit};
use crate::priced::Quantity;
use crate::query::{Header, Kind};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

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
    metered::price(source, &query.header, Kind::Image, |_, quote| {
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
        }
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
