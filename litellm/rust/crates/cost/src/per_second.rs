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
}
