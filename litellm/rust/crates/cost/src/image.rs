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
use crate::price::{ImageSize, InputUnit, Meter, OutputUnit, Resolution, TokenKind};
use crate::priced::Quantity;
use crate::query::{Header, Kind, PriceSource, Provider, TokenUsage, TokensQuery};
use crate::receipt::{PriceOutcome, Unpriced};
use crate::row::{LoweredRow, RowSource};
use crate::tokens;

const INPUT_IMAGE: Meter = Meter::Input(InputUnit::Image);
const OUTPUT_IMAGE: Meter = Meter::Output(OutputUnit::Image(None));
const INPUT_PIXEL: Meter = Meter::Input(InputUnit::Pixel);
const OUTPUT_PIXEL: Meter = Meter::Output(OutputUnit::Pixel);
const PIXELS_PER_MEGAPIXEL: u64 = 1_048_576;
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
    /// RunwayML's `WIDTH:HEIGHT` ratio, the one the request names or else the one the response rendered
    #[cfg_attr(feature = "serde", serde(default))]
    pub ratio: Option<Box<str>>,
    /// The `size` the request names, which RunwayML maps to a ratio when the call gives none
    #[cfg_attr(feature = "serde", serde(default))]
    pub requested_size: Option<Box<str>>,
    /// Each returned image that carries a URL or data, for a provider that prices every image by its own size
    #[cfg_attr(feature = "serde", serde(default))]
    pub returned: Vec<ReturnedImage>,
    /// The quality the call settled on, which xAI reads as `auto` when nothing names one
    #[cfg_attr(feature = "serde", serde(default))]
    pub quality: Option<Box<str>>,
    /// The request's `resolution`, as xAI and fal.ai spell it
    #[cfg_attr(feature = "serde", serde(default))]
    pub resolution: Option<Box<str>>,
    /// The call is an image edit
    #[cfg_attr(feature = "serde", serde(default))]
    pub edit: bool,
    /// The response carries fal.ai's `x-fal-billable-units` header with a usable count
    #[cfg_attr(feature = "serde", serde(default))]
    pub reports_billable_units: bool,
    /// fal.ai: the count the `x-fal-billable-units` header reports, which a row with a unit rate bills ahead of
    /// every other price
    #[cfg_attr(feature = "serde", serde(default))]
    pub billable_units: Option<f64>,
    /// OpenAI and Azure: the deployment's own row prices tokens and no image unit, so the usage is billed whatever
    /// the model is named
    #[cfg_attr(feature = "serde", serde(default))]
    pub token_priced_row: bool,
    /// The response carries `svg_usage`, the tokens a second model spent authoring an SVG
    #[cfg_attr(feature = "serde", serde(default))]
    pub svg_authoring: bool,
    /// The request's `steps`, which picks a Bedrock Stability 1 model's row
    #[cfg_attr(feature = "serde", serde(default))]
    pub steps: Option<u64>,
    /// Volcengine and RunwayML: the row holds only the prices one source set (a deployment, a runtime
    /// registration), and an image it does not price is left for the query on the next source's row
    #[cfg_attr(feature = "serde", serde(default))]
    pub own_prices_only: bool,
    /// fal.ai: no size keyed row and no megapixel price applies, so each image bills the row's flat price
    #[cfg_attr(feature = "serde", serde(default))]
    pub flat_price_per_image: bool,
    /// The call reached Python's default calculator, which bills the first unit price the row lists whatever the
    /// provider
    #[cfg_attr(feature = "serde", serde(default))]
    pub first_listed_unit: bool,
}

/// The price of one image at the resolution the request names, tried as written and then in upper case
fn resolution_meter(quote: &crate::quote::Quote<'_>, resolution: &str) -> Option<Meter> {
    [resolution.to_owned(), resolution.to_uppercase()]
        .iter()
        .filter_map(|size| ImageSize::new(size))
        .map(|size| Meter::Output(OutputUnit::Image(Some(size))))
        .find(|meter| quote.rate(meter).is_some())
}

/// What Volcengine's calculator reads off one returned image
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct ReturnedImage {
    /// `WIDTHxHEIGHT` as the provider reports it
    pub size: Option<Box<str>>,
    /// The image is a layer above the base, `z_index > 0`
    #[cfg_attr(feature = "serde", serde(default))]
    pub layer: bool,
}

const RUNWAYML_MAX_720P_SHORT_SIDE: u64 = 720;
const VOLCENGINE_LOW_TIER_MAX_PIXELS: f64 = 1536.0 * 1536.0 * 1.05 * 1.05;
const VOLCENGINE_MID_TIER_MAX_PIXELS: f64 = 2048.0 * 2048.0 * 1.05 * 1.05;

/// Two decimal numbers around `separator`, as `str.isdigit` and `int` read them
fn pair(text: &str, separator: char) -> Option<(u64, u64)> {
    let (first, second) = text.split_once(separator)?;
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
    (digits(first) && digits(second))
        .then(|| Some((first.parse().ok()?, second.parse().ok()?)))
        .flatten()
}

/// `runwayml.py` `_resolution_tier` over the ratio the calculator settles on
fn runwayml_tier(query: &ImageQuery) -> Option<Resolution> {
    let short_side = match (&query.ratio, &query.requested_size) {
        (Some(ratio), _) => pair(ratio, ':').map(|(width, height)| width.min(height))?,
        (None, Some(size)) if size.as_ref() == "1024x1024" => 1024,
        // `RUNWAYML_IMAGE_SIZE_TO_RATIO` maps every other size to a ratio whose short side is 1080
        (None, Some(_)) => 1080,
        (None, None) => return None,
    };
    Resolution::new(match short_side <= RUNWAYML_MAX_720P_SHORT_SIDE {
        true => "720p",
        false => "1080p",
    })
}

/// `volcengine.py` `_price_lookups`: the meters one returned image reads, first listed wins
fn volcengine_meters(image: &ReturnedImage, layer_decomposition: bool) -> Vec<Meter> {
    let pixels = image
        .size
        .as_deref()
        .and_then(|size| pair(size, 'x'))
        .map(|(width, height)| width.saturating_mul(height) as f64);
    let tiers: &[&str] = match pixels {
        None => &[],
        Some(pixels) if pixels <= VOLCENGINE_LOW_TIER_MAX_PIXELS => &["1K"],
        Some(pixels) if pixels <= VOLCENGINE_MID_TIER_MAX_PIXELS => &["2K"],
        Some(_) => &["4K", "2K"],
    };
    let sizes = || tiers.iter().filter_map(|tier| ImageSize::new(tier));
    let entry = |layer| move |size| Meter::Output(OutputUnit::EntryImage { size, layer });
    sizes()
        .filter(|_| layer_decomposition)
        .map(entry(true))
        .chain(sizes().flat_map(|size| {
            [
                entry(false)(size.clone()),
                Meter::Output(OutputUnit::Image(Some(size))),
            ]
        }))
        .chain([OUTPUT_IMAGE])
        .collect()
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
    /// RunwayML: every returned image at its resolution tier's price, else at the per-image price
    ResolutionTier,
    /// Volcengine: every returned image at its own size tier's price, plus the input images beyond the free ones
    SizeTierPerImage,
    /// Gemini and Vertex AI: token usage, else every returned image. Search grounding stays in Python
    GroundedTokensOrReturnedImages,
    /// Azure AI: token usage, else the requested images at the output image price
    TokensOrRequestedImages,
    /// OpenAI and Azure `gpt-image` models: token usage, and nothing without it
    TokensOnly,
    /// xAI: a low quality 1k or 2k image at its resolution price. Any other call stays in Python
    LowQualityResolution,
    /// fal.ai: every returned image at the requested resolution's price. Billable units and the quality and size
    /// keyed rows stay in Python
    RequestedResolution,
    /// Bedrock: every returned image at the per-image price. A Stability 1 model reads the row named for its size
    /// and step count. The calculators never read a deployment's own prices, so those stay in Python
    Bedrock,
}

/// The row a Bedrock image model is priced on: Titan, Stability 3, and Stable Image models by their own name, any
/// other model as Stability 1 by `<size>/<50-steps or max-steps>/<model>`
fn bedrock_candidate(
    candidate: &crate::query::Candidate,
    query: &ImageQuery,
) -> crate::query::Candidate {
    let model = &*candidate.model;
    if ["amazon.titan", "sd3", "stable-image"]
        .iter()
        .any(|family| model.contains(family))
    {
        return candidate.clone();
    }
    let size = query.requested_size.as_deref().unwrap_or("1024-x-1024");
    let steps = match query.steps {
        Some(steps) if steps > 50 => "max-steps",
        _ => "50-steps",
    };
    crate::query::Candidate {
        model: format!("{size}/{steps}/{model}").into(),
        provider: candidate.provider.clone(),
    }
}

fn rule(header: &Header) -> Rule {
    match header
        .candidates
        .first()
        .map(|candidate| &candidate.provider)
    {
        Some(Provider::Other(name)) => match name.as_str() {
            "aiml" | "cometapi" | "recraft" => Rule::ReturnedImages,
            "dashscope" | "qwencloud" | "qwen_ai_platform" => Rule::ReturnedAndInputImages,
            "tencent" => Rule::TokensOrReturnedImages,
            "runwayml" => Rule::ResolutionTier,
            "volcengine" => Rule::SizeTierPerImage,
            "xai" => Rule::LowQualityResolution,
            "gemini" => Rule::GroundedTokensOrReturnedImages,
            "openai" | "azure" if gpt_image(header) => Rule::TokensOnly,
            "fal_ai" => Rule::RequestedResolution,
            _ => Rule::FirstListedUnit,
        },
        Some(Provider::Bedrock) => Rule::Bedrock,
        Some(Provider::VertexAi) => Rule::GroundedTokensOrReturnedImages,
        Some(Provider::AzureAi) => Rule::TokensOrRequestedImages,
        _ => Rule::FirstListedUnit,
    }
}

/// `_openai_image_cost_from_usage` bills a model named `gpt-image` from its usage
fn gpt_image(header: &Header) -> bool {
    header
        .candidates
        .first()
        .is_some_and(|candidate| candidate.model.to_lowercase().contains("gpt-image"))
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
    let rule = if query.first_listed_unit {
        Rule::FirstListedUnit
    } else if query.token_priced_row {
        Rule::TokensOnly
    } else {
        rule(&query.header)
    };
    let by_token = matches!(
        rule,
        Rule::TokensOrReturnedImages
            | Rule::GroundedTokensOrReturnedImages
            | Rule::TokensOrRequestedImages
            | Rule::TokensOnly
    );
    if by_token {
        let grounded = query
            .tokens
            .as_ref()
            .is_some_and(|tokens| tokens.usage.web_search.is_some());
        let stays_in_python = match rule {
            Rule::GroundedTokensOrReturnedImages => grounded,
            Rule::TokensOnly => query.svg_authoring,
            _ => false,
        };
        if stays_in_python {
            return Unpriced::NotPorted(Kind::Image).into();
        }
        if let Some(billed) =
            token_usage(query).filter(|_| lists_a_token_rate(source, &query.header))
        {
            return tokens::price_located_usage(
                source,
                &TokensQuery {
                    header: query.header.clone(),
                    usage: billed,
                    requested_model: None,
                    model_router_fee: None,
                },
                Kind::Image,
            );
        }
    }
    let catalog_only = rule == Rule::Bedrock;
    let reported = rule == Rule::LowQualityResolution && query.header.reported.is_some();
    // a located call billed per returned image carries the regional uplift, which Python multiplies in
    let located = rule == Rule::GroundedTokensOrReturnedImages
        && query.header.basis.vertex_location.is_some();
    if (catalog_only && query.header.source != PriceSource::Catalog) || reported || located {
        return Unpriced::NotPorted(Kind::Image).into();
    }
    let bedrock_header;
    let header = if rule == Rule::Bedrock {
        bedrock_header = Header {
            candidates: query
                .header
                .candidates
                .iter()
                .map(|candidate| bedrock_candidate(candidate, query))
                .collect(),
            ..query.header.clone()
        };
        &bedrock_header
    } else {
        &query.header
    };
    metered::price_row(source, header, Kind::Image, |facts, _, quote| {
        let returned = Charge::completion(OUTPUT_IMAGE, Quantity::Count(query.returned_images));
        let lists_output = quote.rate(&OUTPUT_IMAGE).is_some();
        match rule {
            Rule::FirstListedUnit => {}
            // a deployment's own row may list a flat price per returned image, which the cost map rows never bill
            Rule::TokensOnly if query.header.source == PriceSource::Catalog => {
                return Billed::Charges(Vec::new());
            }
            Rule::TokensOnly => {
                return Billed::Charges(lists_output.then_some(returned).into_iter().collect());
            }
            Rule::TokensOrRequestedImages => {
                let images = query.images.unwrap_or(query.returned_images);
                return match (lists_output, quote.rate(&INPUT_PIXEL).is_some()) {
                    (true, _) => Billed::Charges(vec![Charge::completion(
                        OUTPUT_IMAGE,
                        Quantity::Count(images),
                    )]),
                    (false, true) => Billed::NotPorted,
                    // a deployment's row may carry the pixel price under a key the row handed over does not hold
                    (false, false) if query.header.source != PriceSource::Catalog => {
                        Billed::NotPorted
                    }
                    (false, false) => Billed::Charges(Vec::new()),
                };
            }
            Rule::ReturnedImages
            | Rule::Bedrock
            | Rule::TokensOrReturnedImages
            | Rule::GroundedTokensOrReturnedImages => {
                return Billed::Charges(lists_output.then_some(returned).into_iter().collect());
            }
            Rule::ResolutionTier => {
                let meter = runwayml_tier(query)
                    .map(|tier| Meter::Output(OutputUnit::ImageAt(tier)))
                    .filter(|meter| quote.rate(meter).is_some())
                    .or(lists_output.then_some(OUTPUT_IMAGE));
                if query.own_prices_only && meter.is_none() {
                    return Billed::NextCandidate;
                }
                return Billed::Charges(
                    meter
                        .map(|meter| {
                            Charge::completion(meter, Quantity::Count(query.returned_images))
                        })
                        .into_iter()
                        .collect(),
                );
            }
            Rule::SizeTierPerImage => {
                let layer_decomposition = query.returned.iter().any(|image| image.layer);
                let outputs: Vec<Charge> = query
                    .returned
                    .iter()
                    .filter_map(|image| {
                        volcengine_meters(image, layer_decomposition)
                            .into_iter()
                            .find(|meter| quote.rate(meter).is_some())
                            .map(|meter| Charge::completion(meter, Quantity::Count(1)))
                    })
                    .collect();
                if query.own_prices_only && outputs.len() < query.returned.len() {
                    return Billed::NextCandidate;
                }
                let inputs = quote.rate(&INPUT_IMAGE).is_some().then(|| {
                    Charge::prompt(
                        INPUT_IMAGE,
                        Quantity::Count(
                            query
                                .billable_input_images
                                .saturating_sub(facts.free_input_images),
                        ),
                    )
                });
                return Billed::Summed(outputs.into_iter().chain(inputs).collect());
            }
            Rule::LowQualityResolution => {
                let quality = query.quality.as_deref().unwrap_or("auto");
                let resolution = query.resolution.as_deref().unwrap_or("1k");
                let low = quality == "low" || (quality == "auto" && !query.edit);
                let meter = (low && matches!(resolution, "1k" | "2k"))
                    .then(|| ImageSize::new(&resolution.to_uppercase()))
                    .flatten()
                    .map(|size| Meter::Output(OutputUnit::Image(Some(size))))
                    .filter(|meter| quote.rate(meter).is_some());
                if let Some(meter) = meter {
                    let images = query.images.unwrap_or(query.returned_images);
                    return Billed::Charges(vec![Charge::completion(
                        meter,
                        Quantity::Count(images),
                    )]);
                }
                // any other xAI call is priced by the size and quality keyed row names Python's default
                // calculator tries, which this handler does not walk
                return Billed::NotPorted;
            }
            Rule::RequestedResolution
                if query.billable_units.is_some()
                    && quote
                        .rate(&Meter::Output(OutputUnit::BillableUnit))
                        .is_some() =>
            {
                return Billed::Charges(
                    query
                        .billable_units
                        .map(|units| {
                            Charge::completion(
                                Meter::Output(OutputUnit::BillableUnit),
                                Quantity::Fraction(units),
                            )
                        })
                        .into_iter()
                        .collect(),
                );
            }
            Rule::RequestedResolution if !query.returned.is_empty() => {
                let by_megapixel = quote.rate(&OUTPUT_PIXEL).is_some();
                return Billed::Summed(
                    query
                        .returned
                        .iter()
                        .filter_map(|image| {
                            let megapixels = image
                                .size
                                .as_deref()
                                .filter(|_| by_megapixel)
                                .and_then(|size| pair(size, 'x'))
                                .map(|(width, height)| {
                                    width.saturating_mul(height).div_ceil(PIXELS_PER_MEGAPIXEL)
                                });
                            match megapixels {
                                Some(megapixels) => Some(
                                    Charge::completion(
                                        OUTPUT_PIXEL,
                                        Quantity::Count(PIXELS_PER_MEGAPIXEL),
                                    )
                                    .times(megapixels),
                                ),
                                None => lists_output
                                    .then(|| Charge::completion(OUTPUT_IMAGE, Quantity::Count(1))),
                            }
                        })
                        .collect(),
                );
            }
            // a row the caller hands over bills the requested resolution's price, else its one flat price
            Rule::RequestedResolution if query.header.source != PriceSource::Catalog => {
                let meter = query
                    .resolution
                    .as_deref()
                    .and_then(|resolution| resolution_meter(quote, resolution))
                    .or(lists_output.then_some(OUTPUT_IMAGE));
                return match meter {
                    Some(meter) => Billed::Charges(vec![Charge::completion(
                        meter,
                        Quantity::Count(query.returned_images),
                    )]),
                    None => Billed::NotPorted,
                };
            }
            Rule::RequestedResolution => {
                let units = quote
                    .rate(&Meter::Output(OutputUnit::BillableUnit))
                    .is_some();
                let meter = query
                    .resolution
                    .as_deref()
                    .and_then(|resolution| resolution_meter(quote, resolution));
                return match meter {
                    Some(meter) if !(units && query.reports_billable_units) => {
                        Billed::Charges(vec![Charge::completion(
                            meter,
                            Quantity::Count(query.returned_images),
                        )])
                    }
                    None if query.flat_price_per_image
                        && !(units && query.reports_billable_units) =>
                    {
                        // Python adds the flat price once for every image, and nothing on a row without one
                        let each = lists_output
                            .then(|| Charge::completion(OUTPUT_IMAGE, Quantity::Count(1)));
                        let count = usize::try_from(query.returned_images).unwrap_or(usize::MAX);
                        Billed::Summed(each.into_iter().cycle().take(count).collect())
                    }
                    _ => Billed::NotPorted,
                };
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

/// The token rates an image row may list. A deployment's own row that lists none bills per returned image even
/// when the response reports tokens, as `calculate_image_response_cost_from_usage` does
const TOKEN_METERS: [Meter; 4] = [
    Meter::TEXT_INPUT,
    Meter::TEXT_OUTPUT,
    Meter::Input(InputUnit::Token(TokenKind::Image)),
    Meter::Output(OutputUnit::Token(TokenKind::Image)),
];

fn lists_a_token_rate<S: RowSource>(source: &S, header: &Header) -> bool {
    match &header.source {
        PriceSource::Row { row: at, .. } => source.row(at).is_some_and(|row| {
            let quote = row
                .prices()
                .flat()
                .quote(&metered::call_of(&header.basis), 0);
            TOKEN_METERS.iter().any(|meter| quote.rate(meter).is_some())
        }),
        _ => true,
    }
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

    use super::ImageTokens;
    use super::{INPUT_IMAGE, INPUT_PIXEL, ImageQuery, OUTPUT_IMAGE, PixelSize, price};
    use crate::price::{ImageSize, Meter, OutputUnit};
    use crate::query::{Provider, TokenUsage};
    use crate::testing::{TestSource, candidate, header, total_of, unit_row, usage};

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
            ratio: None,
            requested_size: None,
            returned: Vec::new(),
            quality: None,
            resolution: None,
            edit: false,
            reports_billable_units: false,
            billable_units: None,
            token_priced_row: false,
            svg_authoring: false,
            first_listed_unit: false,
            flat_price_per_image: false,
            own_prices_only: false,
            steps: None,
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
            ratio: None,
            requested_size: None,
            returned: Vec::new(),
            quality: None,
            resolution: None,
            edit: false,
            reports_billable_units: false,
            billable_units: None,
            token_priced_row: false,
            svg_authoring: false,
            first_listed_unit: false,
            flat_price_per_image: false,
            own_prices_only: false,
            steps: None,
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
    #[case::qwencloud_bills_every_returned_image(
        &[(OUTPUT_IMAGE, 0.5), (INPUT_IMAGE, 0.25)],
        returned("qwencloud", 2, 3),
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
    #[case::any_provider_that_reached_the_default_calculator(
        &[(OUTPUT_IMAGE, 0.5)],
        ImageQuery {
            header: header(vec![candidate(Provider::Other("tencent".into()), "dall-e-3")]),
            first_listed_unit: true,
            ..request(Some(3), None)
        },
        1.5
    )]
    fn bills_the_first_unit_price_the_row_lists(
        #[case] rates: &[(Meter, f64)],
        #[case] query: ImageQuery,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("dall-e-3", unit_row(rates));
        assert_eq!(total_of(price(&source, &query)), expected);
    }

    fn two_k() -> Meter {
        Meter::Output(OutputUnit::Image(ImageSize::new("2K")))
    }

    fn volcengine_image(size: &str, own_prices_only: bool) -> ImageQuery {
        ImageQuery {
            returned: vec![super::ReturnedImage {
                size: Some(size.into()),
                layer: false,
            }],
            own_prices_only,
            ..returned("volcengine", 0, 0)
        }
    }

    #[rstest]
    #[case::an_image_the_row_prices(volcengine_image("2048x2048", true), Some(0.75))]
    #[case::an_image_a_deployments_own_prices_leave_out(volcengine_image("1024x1024", true), None)]
    #[case::an_image_the_merged_row_leaves_out(volcengine_image("1024x1024", false), Some(0.0))]
    #[case::a_runwayml_call_a_sources_own_prices_leave_out(
        ImageQuery { own_prices_only: true, ..returned("runwayml", 2, 0) },
        None
    )]
    #[case::a_runwayml_call_the_last_row_leaves_out(returned("runwayml", 2, 0), Some(0.0))]
    fn volcengine_leaves_an_image_a_deployment_does_not_price_to_the_merged_row(
        #[case] query: ImageQuery,
        #[case] expected: Option<f64>,
    ) {
        let source = TestSource::with_row("flux", unit_row(&[(two_k(), 0.75)]));
        let total = match price(&source, &query) {
            crate::receipt::PriceOutcome::Priced(receipt) => Some(receipt.total),
            crate::receipt::PriceOutcome::Unpriced(_) => None,
        };
        assert_eq!(total, expected);
    }

    fn at_resolution(provider: &str, resolution: Option<&str>) -> ImageQuery {
        ImageQuery {
            resolution: resolution.map(Into::into),
            ..returned(provider, 2, 0)
        }
    }

    #[rstest]
    #[case::fal_ai_bills_returned_images_at_the_resolution(
        at_resolution("fal_ai", Some("2k")),
        Some(1.5)
    )]
    #[case::fal_ai_bills_the_units_the_header_reports_ahead_of_the_resolution(
        ImageQuery { billable_units: Some(2.5), ..at_resolution("fal_ai", Some("2K")) },
        Some(2.5 * 0.125)
    )]
    #[case::fal_ai_without_a_resolution_stays_in_python(at_resolution("fal_ai", None), None)]
    #[case::fal_ai_without_a_resolution_or_flat_price_row_bills_nothing(
        ImageQuery { flat_price_per_image: true, ..at_resolution("fal_ai", None) },
        Some(0.0)
    )]
    #[case::fal_ai_with_an_unlisted_resolution_stays_in_python(
        at_resolution("fal_ai", Some("8K")),
        None
    )]
    #[case::fal_ai_with_reported_billable_units_stays_in_python(
        ImageQuery { reports_billable_units: true, ..at_resolution("fal_ai", Some("2K")) },
        None
    )]
    #[case::xai_bills_requested_images_at_the_resolution(
        at_resolution("xai", Some("2k")),
        Some(6.75)
    )]
    #[case::xai_high_quality_stays_in_python(
        ImageQuery { quality: Some("high".into()), ..at_resolution("xai", Some("2k")) },
        None
    )]
    #[case::xai_edit_at_automatic_quality_stays_in_python(
        ImageQuery { edit: true, ..at_resolution("xai", Some("2k")) },
        None
    )]
    #[case::xai_unlisted_resolution_stays_in_python(at_resolution("xai", Some("4k")), None)]
    fn a_resolution_priced_provider_reads_the_resolution_the_request_names(
        #[case] query: ImageQuery,
        #[case] expected: Option<f64>,
    ) {
        let rates = [
            (INPUT_IMAGE, 4.0),
            (two_k(), 0.75),
            (Meter::Output(OutputUnit::BillableUnit), 0.125),
        ];
        let source = TestSource::with_row("flux", unit_row(&rates));
        let total = match price(&source, &query) {
            crate::receipt::PriceOutcome::Priced(receipt) => Some(receipt.total),
            crate::receipt::PriceOutcome::Unpriced(_) => None,
        };
        assert_eq!(total, expected);
    }

    fn sized(size: Option<&str>) -> super::ReturnedImage {
        super::ReturnedImage {
            size: size.map(Into::into),
            layer: false,
        }
    }

    #[rstest]
    #[case::each_started_megapixel_of_a_sized_image(
        &[(OUTPUT_IMAGE, 0.5), (Meter::Output(OutputUnit::Pixel), 2e-6)],
        vec![sized(Some("1024x1025")), sized(Some("1024x1024"))],
        2e-6 * 1_048_576.0 * 2.0 + 2e-6 * 1_048_576.0
    )]
    #[case::the_flat_price_for_an_image_without_a_size(
        &[(OUTPUT_IMAGE, 0.5), (Meter::Output(OutputUnit::Pixel), 2e-6)],
        vec![sized(None), sized(Some("1000x1000"))],
        0.5 + 2e-6 * 1_048_576.0
    )]
    #[case::the_flat_price_on_a_row_without_a_pixel_price(
        &[(OUTPUT_IMAGE, 0.5)],
        vec![sized(Some("1024x1024")), sized(None)],
        1.0
    )]
    fn fal_ai_bills_every_returned_image_by_the_megapixel_or_at_the_flat_price(
        #[case] rates: &[(Meter, f64)],
        #[case] images: Vec<super::ReturnedImage>,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("flux", unit_row(rates));
        let query = ImageQuery {
            returned: images,
            ..returned("fal_ai", 2, 0)
        };

        assert_eq!(total_of(price(&source, &query)), expected);
    }

    fn with_usage(provider: Provider, model: &str, usage: TokenUsage) -> ImageQuery {
        ImageQuery {
            header: header(vec![candidate(provider, model)]),
            tokens: Some(ImageTokens {
                usage,
                unitemized_output: 0,
                itemized: true,
            }),
            ..returned("unused", 2, 0)
        }
    }

    fn other(name: &str) -> Provider {
        Provider::Other(name.into())
    }

    fn grounded() -> TokenUsage {
        TokenUsage {
            web_search: Some(crate::query::WebSearchUse {
                requests: 1,
                context: None,
            }),
            ..usage(10, 20)
        }
    }

    fn in_region(query: ImageQuery) -> ImageQuery {
        let mut query = query;
        query.header.basis.vertex_location = Some("us-central1".into());
        query
    }

    #[rstest]
    #[case::gemini_bills_usage_by_token(
        with_usage(other("gemini"), "flux", usage(10, 20)),
        Some(50.0)
    )]
    #[case::vertex_ai_bills_usage_by_token(
        with_usage(Provider::VertexAi, "flux", usage(10, 20)),
        Some(50.0)
    )]
    #[case::azure_ai_bills_usage_by_token(
        with_usage(Provider::AzureAi, "flux", usage(10, 20)),
        Some(50.0)
    )]
    #[case::openai_gpt_image_bills_usage_by_token(
        with_usage(other("openai"), "GPT-Image-9", usage(10, 20)),
        Some(50.0)
    )]
    #[case::openai_gpt_image_without_usage_is_free(
        with_usage(other("openai"), "gpt-image-9", usage(0, 0)),
        Some(0.0)
    )]
    #[case::gemini_without_usage_bills_returned_images(
        with_usage(other("gemini"), "flux", usage(0, 0)),
        Some(1.0)
    )]
    #[case::azure_ai_without_usage_bills_requested_images(
        with_usage(Provider::AzureAi, "flux", usage(0, 0)),
        Some(4.5)
    )]
    #[case::grounded_gemini_stays_in_python(with_usage(other("gemini"), "flux", grounded()), None)]
    #[case::vertex_ai_in_a_region_bills_usage_by_token(
        in_region(with_usage(Provider::VertexAi, "flux", usage(10, 20))),
        Some(50.0)
    )]
    #[case::vertex_ai_in_a_region_per_image_stays_in_python(
        in_region(ImageQuery { tokens: None, ..with_usage(Provider::VertexAi, "flux", usage(10, 20)) }),
        None
    )]
    #[case::a_token_priced_row_bills_usage_under_any_model_name(
        ImageQuery { token_priced_row: true, ..with_usage(other("openai"), "dall-e-9", usage(10, 20)) },
        Some(10.0 * 1.0 + 20.0 * 2.0)
    )]
    #[case::svg_authoring_stays_in_python(
        ImageQuery { svg_authoring: true, ..with_usage(other("openai"), "gpt-image-9", usage(10, 20)) },
        None
    )]
    fn a_token_priced_image_provider_bills_usage_before_images(
        #[case] query: ImageQuery,
        #[case] expected: Option<f64>,
    ) {
        let rates = [
            (Meter::TEXT_INPUT, 1.0),
            (Meter::TEXT_OUTPUT, 2.0),
            (OUTPUT_IMAGE, 0.5),
        ];
        let model = &*query.header.candidates[0].model;
        let source = TestSource::with_row(model, unit_row(&rates));
        let total = match price(&source, &query) {
            crate::receipt::PriceOutcome::Priced(receipt) => Some(receipt.total),
            crate::receipt::PriceOutcome::Unpriced(_) => None,
        };
        assert_eq!(total, expected);
    }

    #[rstest]
    #[case::regional(Some("us-central1"), 75.0)]
    #[case::global(Some("global"), 50.0)]
    #[case::unlocated(None, 50.0)]
    fn vertex_ai_image_tokens_carry_the_regional_uplift(
        #[case] location: Option<&str>,
        #[case] expected: f64,
    ) {
        let mut query = with_usage(Provider::VertexAi, "flux", usage(10, 20));
        query.header.basis.vertex_location = location.map(Into::into);
        let row = crate::testing::TestRow {
            adjustments: crate::price::Adjustments::new(
                crate::money::Multiplier::new(1.5)
                    .map(|factor| (crate::price::Uplift::NonGlobalEndpoint, factor)),
            ),
            ..unit_row(&[(Meter::TEXT_INPUT, 1.0), (Meter::TEXT_OUTPUT, 2.0)])
        };
        let source = TestSource::with_row("flux", row);
        assert_eq!(crate::testing::total_of(price(&source, &query)), expected);
    }

    fn on_its_own_row(query: ImageQuery) -> ImageQuery {
        let row = crate::testing::row_ref(&query.header.candidates[0].model);
        let mut query = query;
        query.header.source = crate::query::PriceSource::Row {
            row,
            breakdown_by_name: false,
        };
        query
    }

    #[rstest]
    #[case::usage_bills_by_token_where_the_row_lists_a_token_price(
        &[(Meter::TEXT_INPUT, 1.0), (Meter::TEXT_OUTPUT, 2.0), (OUTPUT_IMAGE, 0.5)],
        with_usage(other("openai"), "gpt-image-9", usage(10, 20)),
        Some(50.0)
    )]
    #[case::usage_bills_returned_images_where_the_row_lists_no_token_price(
        &[(OUTPUT_IMAGE, 0.5)],
        with_usage(other("openai"), "gpt-image-9", usage(10, 20)),
        Some(1.0)
    )]
    #[case::openai_gpt_image_without_usage_bills_returned_images(
        &[(Meter::TEXT_INPUT, 1.0), (OUTPUT_IMAGE, 0.5)],
        with_usage(other("openai"), "gpt-image-9", usage(0, 0)),
        Some(1.0)
    )]
    #[case::azure_ai_without_usage_or_an_image_price_stays_in_python(
        &[(Meter::TEXT_INPUT, 1.0)],
        with_usage(Provider::AzureAi, "flux", usage(0, 0)),
        None
    )]
    fn a_deployment_row_prices_a_token_billed_image_provider(
        #[case] rates: &[(Meter, f64)],
        #[case] query: ImageQuery,
        #[case] expected: Option<f64>,
    ) {
        let model = &*query.header.candidates[0].model;
        let source = TestSource::with_row(model, unit_row(rates));
        let total = match price(&source, &on_its_own_row(query)) {
            crate::receipt::PriceOutcome::Priced(receipt) => Some(receipt.total),
            crate::receipt::PriceOutcome::Unpriced(_) => None,
        };
        assert_eq!(total, expected);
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
