/// What a call billed by its length costs, in USD
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PerSecondCost {
    pub input: f64,
    pub output: f64,
}

/// Bills `seconds` at one rate only: a positive output rate, otherwise the input rate. A row that writes the same rate
/// into both fields is therefore billed once
pub fn cost_per_second(
    input_rate: Option<f64>,
    output_rate: Option<f64>,
    seconds: f64,
) -> PerSecondCost {
    match (input_rate, output_rate) {
        (_, Some(rate)) if rate > 0.0 => PerSecondCost {
            input: 0.0,
            output: rate * seconds,
        },
        (Some(rate), _) => PerSecondCost {
            input: rate * seconds,
            output: 0.0,
        },
        _ => PerSecondCost::default(),
    }
}

/// The fields of a price row that decide whether a call is billed by its length, and at what rate
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LengthRates {
    pub input_cost_per_token: Option<f64>,
    pub output_cost_per_token: Option<f64>,
    pub tiered: bool,
    pub mode: Option<String>,
    pub cost_per_second: Option<f64>,
    pub input_cost_per_second: Option<f64>,
    pub output_cost_per_second: Option<f64>,
}

/// How long a call ran, and how long the audio it sent was
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CallLength {
    pub response_time_ms: Option<f64>,
    pub audio_seconds: f64,
    /// Set for a transcription call, which bills its audio whatever the row's mode
    pub bills_audio_seconds: bool,
}

const WALL_CLOCK_MODES: [&str; 5] = [
    "audio_transcription",
    "chat",
    "completion",
    "embedding",
    "responses",
];

/// What a row with a per-second rate and no token price bills a call: its first listed rate times the audio length
/// for a transcription, otherwise times the wall-clock time. `None` where the row is priced another way
pub fn length_cost(rates: &LengthRates, length: CallLength) -> Option<f64> {
    let positive = |rate: Option<f64>| rate.is_some_and(|rate| rate > 0.0);
    let by_token = positive(rates.input_cost_per_token)
        || positive(rates.output_cost_per_token)
        || rates.tiered;
    let wall_clock_mode = rates
        .mode
        .as_deref()
        .is_none_or(|mode| WALL_CLOCK_MODES.contains(&mode));
    if by_token || !wall_clock_mode {
        return None;
    }
    let rate = rates
        .cost_per_second
        .or(rates.input_cost_per_second)
        .or(rates.output_cost_per_second)?;
    let transcribed =
        length.audio_seconds > 0.0 && rates.mode.as_deref() == Some("audio_transcription");
    let seconds = if length.bills_audio_seconds || transcribed {
        length.audio_seconds
    } else {
        length.response_time_ms.unwrap_or(0.0) / 1000.0
    };
    Some(rate * seconds)
}

/// `custom_cost_per_second`: the caller's rate times the wall-clock time
pub fn custom_second_cost(rate: f64, response_time_ms: Option<f64>) -> f64 {
    rate * response_time_ms.unwrap_or(0.0) / 1000.0
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::input_only(Some(0.5), None, 2.0, 0.0)]
    #[case::output_only(None, Some(0.25), 0.0, 1.0)]
    #[case::both_bill_the_output_rate_once(Some(0.5), Some(0.25), 0.0, 1.0)]
    #[case::a_zero_output_rate_leaves_the_input_rate(Some(0.5), Some(0.0), 2.0, 0.0)]
    #[case::a_zero_output_rate_alone_is_free(None, Some(0.0), 0.0, 0.0)]
    #[case::no_rate_is_free(None, None, 0.0, 0.0)]
    fn four_seconds_bill_at_one_rate(
        #[case] input_rate: Option<f64>,
        #[case] output_rate: Option<f64>,
        #[case] input: f64,
        #[case] output: f64,
    ) {
        assert_eq!(
            cost_per_second(input_rate, output_rate, 4.0),
            PerSecondCost { input, output }
        );
    }

    fn per_second(mode: Option<&str>) -> LengthRates {
        LengthRates {
            mode: mode.map(str::to_owned),
            input_cost_per_second: Some(0.5),
            ..LengthRates::default()
        }
    }

    const RAN: CallLength = CallLength {
        response_time_ms: Some(4000.0),
        audio_seconds: 10.0,
        bills_audio_seconds: false,
    };

    #[rstest]
    #[case::chat_bills_wall_clock_time(per_second(Some("chat")), RAN, Some(2.0))]
    #[case::no_mode_bills_wall_clock_time(per_second(None), RAN, Some(2.0))]
    #[case::a_transcription_row_bills_its_audio(
        per_second(Some("audio_transcription")),
        RAN,
        Some(5.0)
    )]
    #[case::a_transcription_call_bills_its_audio_on_any_row(
        per_second(Some("chat")),
        CallLength { bills_audio_seconds: true, ..RAN },
        Some(5.0)
    )]
    #[case::a_transcription_row_without_audio_bills_wall_clock_time(
        per_second(Some("audio_transcription")),
        CallLength { audio_seconds: 0.0, ..RAN },
        Some(2.0)
    )]
    #[case::the_flat_rate_wins(
        LengthRates { cost_per_second: Some(0.25), output_cost_per_second: Some(9.0), ..per_second(Some("chat")) },
        RAN,
        Some(1.0)
    )]
    #[case::the_output_rate_is_last(
        LengthRates { input_cost_per_second: None, output_cost_per_second: Some(0.125), ..per_second(Some("chat")) },
        RAN,
        Some(0.5)
    )]
    #[case::no_response_time_is_free(per_second(Some("chat")), CallLength { response_time_ms: None, ..RAN }, Some(0.0))]
    #[case::a_token_price_is_not_billed_by_length(
        LengthRates { output_cost_per_token: Some(1e-6), ..per_second(Some("chat")) },
        RAN,
        None
    )]
    #[case::a_zero_token_price_is_billed_by_length(
        LengthRates { input_cost_per_token: Some(0.0), ..per_second(Some("chat")) },
        RAN,
        Some(2.0)
    )]
    #[case::a_tiered_row_is_not_billed_by_length(LengthRates { tiered: true, ..per_second(Some("chat")) }, RAN, None)]
    #[case::an_image_row_is_not_billed_by_length(per_second(Some("image_generation")), RAN, None)]
    #[case::a_row_without_a_rate_is_not_billed_by_length(
        LengthRates { input_cost_per_second: None, ..per_second(Some("chat")) },
        RAN,
        None
    )]
    fn a_row_bills_a_call_by_its_length(
        #[case] rates: LengthRates,
        #[case] length: CallLength,
        #[case] expected: Option<f64>,
    ) {
        assert_eq!(length_cost(&rates, length), expected);
    }

    #[rstest]
    #[case::a_timed_call(Some(1500.0), 3.0)]
    #[case::an_untimed_call(None, 0.0)]
    fn a_custom_rate_bills_the_wall_clock_time(
        #[case] response_time_ms: Option<f64>,
        #[case] expected: f64,
    ) {
        assert_eq!(custom_second_cost(2.0, response_time_ms), expected);
    }
}
