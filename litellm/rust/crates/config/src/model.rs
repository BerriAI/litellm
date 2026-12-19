use std::time::{Duration, Instant};

use litellm_router_types::LitellmParams;
use serde::Deserialize;
use veil::Redact;

use crate::{AdditionalFields, Object, Value};

/// The written `litellm_params` can carry credentials inline, so only whether they are set is
/// printed.
#[derive(Clone, Deserialize, Redact)]
#[serde(try_from = "Written")]
pub struct Model {
    pub model_name: String,
    pub litellm_params: LitellmParams,
    #[redact(fixed = 3)]
    pub written_params: Value,
    pub model_info: Object,
    pub blocked: Option<bool>,
    pub additional_fields: AdditionalFields,
}

#[derive(Deserialize)]
struct Written {
    model_name: String,
    litellm_params: Value,
    #[serde(default)]
    model_info: Object,
    blocked: Option<bool>,
    #[serde(flatten)]
    additional_fields: AdditionalFields,
}

impl TryFrom<Written> for Model {
    type Error = serde_yaml_ng::Error;

    fn try_from(written: Written) -> Result<Self, Self::Error> {
        Ok(Self {
            model_name: written.model_name,
            litellm_params: serde_yaml_ng::from_value(written.litellm_params.clone())?,
            written_params: written.litellm_params,
            model_info: written.model_info,
            blocked: written.blocked,
            additional_fields: written.additional_fields,
        })
    }
}

/// A quoted deployment request timeout that can form a positive deadline.
pub fn quoted_request_timeout(params: &LitellmParams) -> Option<Duration> {
    let text = params.extra.get("request_timeout")?.as_str()?;
    let seconds = litellm_python_compat::number::float(text)?;
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|timeout| !timeout.is_zero() && Instant::now().checked_add(*timeout).is_some())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::fraction("2.5", Some(Duration::from_millis(2500)))]
    #[case::padded(" 2.5 ", Some(Duration::from_millis(2500)))]
    #[case::one_nanosecond("1e-9", Some(Duration::from_nanos(1)))]
    #[case::invalid("soon", None)]
    #[case::zero("0", None)]
    #[case::negative("-1", None)]
    #[case::not_a_number("NaN", None)]
    #[case::infinite("inf", None)]
    #[case::out_of_range("1e100", None)]
    #[case::rounds_to_zero("1e-10", None)]
    fn a_quoted_request_timeout_must_spell_a_positive_duration(
        #[case] written: &str,
        #[case] expected: Option<Duration>,
    ) {
        let params: LitellmParams =
            serde_json::from_value(json!({"model": "m", "request_timeout": written})).unwrap();

        assert_eq!(quoted_request_timeout(&params), expected);
    }

    #[test]
    fn a_quoted_request_timeout_must_fit_the_monotonic_clock() {
        let params: LitellmParams =
            serde_json::from_value(json!({"model": "m", "request_timeout": "1e19"})).unwrap();
        let duration = Duration::from_secs(10_000_000_000_000_000_000);
        let expected = Instant::now().checked_add(duration).map(|_| duration);

        assert_eq!(quoted_request_timeout(&params), expected);
    }
}
