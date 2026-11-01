use std::collections::BTreeMap;

use litellm_domain::UnknownVariant;
use litellm_domain::admission::end_user::EndUserSource;
use litellm_domain::admission::priority::GroupAdmission;
use rust_decimal::Decimal;

#[test]
fn end_user_source_names_round_trip() {
    for (source, name) in [
        (EndUserSource::Header, "header"),
        (EndUserSource::BodyUser, "body_user"),
        (
            EndUserSource::AnthropicMetadataUserId,
            "anthropic_metadata_user_id",
        ),
        (EndUserSource::SafetyIdentifier, "safety_identifier"),
    ] {
        assert_eq!(source.name(), name);
        assert_eq!(name.parse::<EndUserSource>(), Ok(source));
    }
    assert_eq!(
        "metadata".parse::<EndUserSource>(),
        Err(UnknownVariant("metadata".to_owned()))
    );
}

#[test]
fn group_admission_defaults_and_rejects_unknown_fields() {
    let empty: GroupAdmission = serde_json::from_str("{}").unwrap();
    assert_eq!(empty, GroupAdmission::default());
    assert_eq!(empty.priority_reservation, BTreeMap::new());
    assert_eq!(empty.default_priority, Decimal::new(25, 2));
    assert_eq!(empty.saturation_threshold, Decimal::new(50, 2));
    assert_eq!(empty.default_max_output_tokens, None);

    let set: GroupAdmission = serde_json::from_str(
        r#"{"priority_reservation":{"high":0.9},"default_priority":0.1,"saturation_threshold":0.8,"default_max_output_tokens":256}"#,
    )
    .unwrap();
    assert_eq!(
        set.priority_reservation,
        BTreeMap::from([("high".to_owned(), Decimal::new(9, 1))])
    );
    assert_eq!(set.default_priority, Decimal::new(1, 1));
    assert_eq!(set.saturation_threshold, Decimal::new(8, 1));
    assert_eq!(set.default_max_output_tokens, Some(256));
    let back: GroupAdmission = serde_json::from_value(serde_json::to_value(&set).unwrap()).unwrap();
    assert_eq!(back, set);

    assert!(serde_json::from_str::<GroupAdmission>(r#"{"default_prio":0.1}"#).is_err());
}
