//! What a Replicate model without a price row bills: the seconds the prediction ran on the GPU, at the price per
//! second the host reads from `litellm.constants` (`chat/providers/replicate.py` `get_replicate_completion_pricing`)

/// How long the prediction ran, as the host read it off the call and the response
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
pub struct Prediction {
    /// The measured request time, 0 when the host has none
    pub total_time_ms: f64,
    pub created: Option<f64>,
    pub ended: Option<f64>,
}

pub fn runtime_cost(usd_per_second: f64, prediction: &Prediction) -> f64 {
    if prediction.total_time_ms != 0.0 {
        return usd_per_second * prediction.total_time_ms / 1000.0;
    }
    let seconds = prediction
        .ended
        .map_or(0.0, |ended| ended - prediction.created.unwrap_or(ended));
    usd_per_second * seconds
}

#[cfg(test)]
mod parity {
    //! `fixtures/replicate_parity.json` was captured once from Python with the default price per second

    use rstest::rstest;
    use serde_json::Value;

    use super::{Prediction, runtime_cost};

    const FIXTURE: &str = include_str!("../fixtures/replicate_parity.json");

    #[rstest]
    #[case::measured_request_time("measured_request_time")]
    #[case::measured_time_wins_over_the_response("measured_time_wins_over_the_response")]
    #[case::response_timestamps("response_timestamps")]
    #[case::no_end_time("no_end_time")]
    #[case::no_start_time("no_start_time")]
    #[case::nothing_reported("nothing_reported")]
    fn a_prediction_bills_its_gpu_seconds(#[case] name: &str) {
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == name)
            .unwrap_or_else(|| panic!("no fixture case {name}"));
        let prediction = Prediction {
            total_time_ms: case["total_time_ms"].as_f64().unwrap(),
            created: case["created"].as_f64(),
            ended: case["ended"].as_f64(),
        };
        assert_eq!(
            runtime_cost(fixture["usd_per_second"].as_f64().unwrap(), &prediction),
            case["cost"].as_f64().unwrap()
        );
    }
}
