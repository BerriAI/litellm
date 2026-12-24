//! The `video` kind, a port of `ProviderVideoGenerationCostCalculator` and `video_generation_cost`
//! (`litellm/cost/video/`). One video bills the first price its row lists: a flat price per video, a rate per
//! video second, or a rate per output second, read for the resolution first. That is multiplied by the video
//! count, and billable input images are added at the input image rate. A cost the provider reported wins when the
//! deployment has no row of its own. `output_cost_per_video_clip` is not lowered into `Prices` yet, so a clip
//! priced row bills its other prices

use std::time::Duration;

use crate::metered::{self, Billed, Charge};
use crate::money::Usd;
use crate::price::{InputUnit, Meter, OutputUnit, Resolution};
use crate::priced::Quantity;
use crate::query::{Header, Kind, PriceSource};
use crate::receipt::PriceOutcome;
use crate::row::RowSource;

const VIDEO: Meter = Meter::Output(OutputUnit::Video);
const VIDEO_SECOND: Meter = Meter::Output(OutputUnit::VideoSecond);
const INPUT_IMAGE: Meter = Meter::Input(InputUnit::Image);
/// The longest resolution label Python turns into an `output_cost_per_second_<resolution>` key
const MAX_RESOLUTION_LABEL: usize = 24;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct VideoQuery {
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub header: Header,
    /// `usage.duration_seconds`, `None` when the provider reported none
    #[cfg_attr(feature = "serde", serde(default))]
    pub duration: Option<Duration>,
    /// `usage.video_resolution` as the provider wrote it, such as `1080p`
    #[cfg_attr(feature = "serde", serde(default))]
    pub resolution: Option<Box<str>>,
    /// `usage.video_count`
    #[cfg_attr(feature = "serde", serde(default))]
    pub video_count: Option<u64>,
    /// `usage.billable_input_image_count`
    #[cfg_attr(feature = "serde", serde(default))]
    pub billable_input_images: u64,
}

pub(crate) fn price<S: RowSource>(source: &S, query: &VideoQuery) -> PriceOutcome {
    let header = &query.header;
    if let (PriceSource::Catalog, Some(reported)) = (&header.source, &header.reported) {
        return match Usd::new(reported.usd) {
            Some(amount) => metered::stated(
                source,
                &Header {
                    reported: None,
                    ..header.clone()
                },
                amount,
            ),
            None => crate::receipt::Unpriced::NotPorted(Kind::Video).into(),
        };
    }
    let videos = query.video_count.filter(|count| *count > 1).unwrap_or(1);
    let length = query.duration.unwrap_or_default();
    let by_resolution = query.resolution.as_deref().and_then(resolution_meter);
    metered::price(
        source,
        &Header {
            reported: None,
            ..header.clone()
        },
        Kind::Video,
        |_, quote| {
            let per_second = by_resolution
                .clone()
                .filter(|meter| quote.rate(meter).is_some())
                .unwrap_or(Meter::Output(OutputUnit::Second(None)));
            let clip = clip_meter(query).filter(|meter| quote.rate(meter).is_some());
            let output = if let Some(clip) = clip {
                Some(Charge::completion(clip, Quantity::Count(videos)))
            } else if quote.rate(&VIDEO).is_some() {
                Some(Charge::completion(VIDEO, Quantity::Count(videos)))
            } else if quote.rate(&VIDEO_SECOND).is_some() {
                Some(Charge::completion(VIDEO_SECOND, Quantity::Duration(length)).times(videos))
            } else if quote.rate(&per_second).is_some() {
                Some(Charge::completion(per_second, Quantity::Duration(length)).times(videos))
            } else {
                None
            };
            let images = (query.duration.is_some() && query.billable_input_images > 0)
                .then(|| Charge::prompt(INPUT_IMAGE, Quantity::Count(query.billable_input_images)));
            Billed::Charges(output.into_iter().chain(images).collect())
        },
    )
}

/// `output_cost_per_second_<resolution>` for a label Python accepts: lowercased, letters, digits and `_` only
fn resolution_meter(resolution: &str) -> Option<Meter> {
    let label: String = resolution
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if label.is_empty() || label.len() > MAX_RESOLUTION_LABEL {
        return None;
    }
    Resolution::new(&label).map(|resolution| Meter::Output(OutputUnit::Second(Some(resolution))))
}

/// The clip price a call's length and resolution name. Python rounds the length to whole seconds, halves to the
/// even one
fn clip_meter(query: &VideoQuery) -> Option<Meter> {
    let seconds = query.duration?.as_secs_f64();
    let resolution = query.resolution.as_deref()?.trim().to_ascii_lowercase();
    (seconds > 0.0).then_some(())?;
    Some(Meter::Output(OutputUnit::VideoClip {
        seconds: seconds.round_ties_even() as u64,
        resolution: Resolution::new(&resolution)?,
    }))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use rstest::rstest;

    use super::{INPUT_IMAGE, VIDEO, VIDEO_SECOND, VideoQuery, price};
    use crate::price::{Meter, OutputUnit, Resolution};
    use crate::query::{Header, PriceSource, Provider, ReportedCost};
    use crate::testing::{TestSource, candidate, header, row_ref, total_of, unit_row};

    const SECOND: Meter = Meter::Output(OutputUnit::Second(None));

    fn second_at(resolution: &str) -> Meter {
        Meter::Output(OutputUnit::Second(Resolution::new(resolution)))
    }

    fn sora(
        seconds: Option<u64>,
        resolution: Option<&str>,
        count: Option<u64>,
        images: u64,
    ) -> VideoQuery {
        VideoQuery {
            header: header(vec![candidate(Provider::Other("openai".into()), "sora-2")]),
            duration: seconds.map(Duration::from_secs),
            resolution: resolution.map(Into::into),
            video_count: count,
            billable_input_images: images,
        }
    }

    #[rstest]
    #[case::flat_price_per_video_wins(&[(VIDEO, 3.0), (VIDEO_SECOND, 0.5), (SECOND, 0.25)], sora(Some(8), None, None, 0), 3.0)]
    #[case::per_video_second(&[(VIDEO_SECOND, 0.5), (SECOND, 0.25)], sora(Some(8), None, None, 0), 4.0)]
    #[case::per_output_second(&[(SECOND, 0.25)], sora(Some(8), None, None, 0), 2.0)]
    #[case::resolution_rate_first(&[(SECOND, 0.25), (second_at("1080p"), 0.5)], sora(Some(8), Some(" 1080P "), None, 0), 4.0)]
    #[case::unlisted_resolution_bills_the_plain_rate(&[(SECOND, 0.25), (second_at("1080p"), 0.5)], sora(Some(8), Some("720p"), None, 0), 2.0)]
    #[case::each_video_bills(&[(SECOND, 0.25)], sora(Some(8), None, Some(3), 0), 6.0)]
    #[case::a_count_of_zero_is_one_video(&[(VIDEO, 3.0)], sora(Some(8), None, Some(0), 0), 3.0)]
    #[case::input_images_are_added(&[(SECOND, 0.25), (INPUT_IMAGE, 0.5)], sora(Some(8), None, None, 2), 3.0)]
    #[case::no_duration_drops_time_and_images(&[(SECOND, 0.25), (INPUT_IMAGE, 0.5)], sora(None, None, None, 2), 0.0)]
    #[case::no_video_price_is_free(&[], sora(Some(8), None, None, 0), 0.0)]
    fn bills_the_first_price_the_row_lists(
        #[case] rates: &[(Meter, f64)],
        #[case] query: VideoQuery,
        #[case] expected: f64,
    ) {
        let source = TestSource::with_row("sora-2", unit_row(rates));
        assert_eq!(total_of(price(&source, &query)), expected);
    }

    /// Python multiplies one video's cost by the count, which differs in the last bit from pricing the summed length
    #[rstest]
    fn the_count_multiplies_one_videos_cost() {
        let source = TestSource::with_row("sora-2", unit_row(&[(SECOND, 0.0825)]));
        let query = VideoQuery {
            duration: Some(Duration::from_millis(7300)),
            ..sora(None, None, Some(5), 0)
        };
        assert_eq!(total_of(price(&source, &query)), 0.0825 * 7.3 * 5.0);
    }

    fn reported(source: PriceSource) -> VideoQuery {
        let plain = sora(Some(8), None, None, 0);
        VideoQuery {
            header: Header {
                source,
                reported: Some(ReportedCost {
                    source: "usage.provider_reported_cost_usd".into(),
                    usd: 1.5,
                }),
                ..plain.header
            },
            ..plain
        }
    }

    #[rstest]
    #[case::wins_over_the_catalog(PriceSource::Catalog, 1.5)]
    #[case::loses_to_a_deployment_row(PriceSource::Row { row: row_ref("sora-2"), breakdown_by_name: false }, 2.0)]
    fn a_provider_reported_cost(#[case] source: PriceSource, #[case] expected: f64) {
        let rows = TestSource::with_row("sora-2", unit_row(&[(SECOND, 0.25)]));
        assert_eq!(total_of(price(&rows, &reported(source))), expected);
    }
}
