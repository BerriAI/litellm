use litellm_domain::usage::ServiceTier;
use litellm_domain::usage::normalize::{OpenAiChatUsage, OpenAiResponsesUsage, UsageError};
use serde_json::json;

fn chat() -> OpenAiChatUsage {
    serde_json::from_value(json!({"prompt_tokens": 10, "completion_tokens": 5})).unwrap()
}

fn responses() -> OpenAiResponsesUsage {
    serde_json::from_value(json!({"input_tokens": 10, "output_tokens": 5})).unwrap()
}

fn tiers(raw: Option<&str>) -> [Result<ServiceTier, UsageError>; 2] {
    [
        chat().normalize(raw).map(|usage| usage.service_tier),
        responses().normalize(raw).map(|usage| usage.service_tier),
    ]
}

#[test]
fn default_and_auto_map_to_standard() {
    for raw in [None, Some("standard"), Some("default"), Some("auto")] {
        assert_eq!(
            tiers(raw),
            [Ok(ServiceTier::Standard), Ok(ServiceTier::Standard)]
        );
    }
}

#[test]
fn flex_priority_and_fast_map_to_their_tiers() {
    for (raw, expected) in [
        ("flex", ServiceTier::Flex),
        ("priority", ServiceTier::Priority),
        ("fast", ServiceTier::Priority),
        ("batch", ServiceTier::Batch),
    ] {
        assert_eq!(tiers(Some(raw)), [Ok(expected), Ok(expected)], "{raw}");
    }
}

#[test]
fn scale_and_unknown_fail_closed() {
    for raw in ["scale", "", "Priority", "turbo"] {
        let refused = Err(UsageError::UnknownServiceTier(raw.to_owned()));
        assert_eq!(tiers(Some(raw)), [refused.clone(), refused], "{raw:?}");
    }
}
