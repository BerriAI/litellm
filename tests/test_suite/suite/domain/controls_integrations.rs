use litellm_domain::controls::{ControlError, DisabledIntegrations, parse_controls};
use litellm_domain::ids::IntegrationId;
use litellm_domain::integrations::policy::{LoggingPolicy, merge};
use serde_json::json;
use ulid::Ulid;

fn id(n: u64) -> IntegrationId {
    IntegrationId::new(Ulid::from_parts(n, u128::from(n)))
}

fn header(value: &str) -> Vec<(String, String)> {
    vec![(
        "x-litellm-disable-integrations".to_owned(),
        value.to_owned(),
    )]
}

#[test]
fn the_header_reads_destination_ids_and_the_no_log_shorthand() {
    let value = format!("{}, no-log, {}", id(1), id(2));
    let parsed = parse_controls(&header(&value), None).unwrap();
    assert_eq!(
        parsed.disable_integrations,
        DisabledIntegrations {
            no_log: true,
            ids: [id(1), id(2)].into_iter().collect(),
        }
    );
    let none = parse_controls(&[], None).unwrap();
    assert!(none.disable_integrations.is_empty());
}

#[test]
fn the_body_object_names_the_same_control() {
    let body = json!({ "disable_integrations": [id(3).to_string()] });
    let parsed = parse_controls(&[], Some(&body)).unwrap();
    assert_eq!(
        parsed.disable_integrations.ids,
        [id(3)].into_iter().collect()
    );
    assert!(!parsed.disable_integrations.no_log);
}

#[test]
fn an_entry_that_names_no_integration_is_refused() {
    let refused = parse_controls(&header("not-an-id"), None).unwrap_err();
    assert_eq!(
        refused,
        ControlError::Invalid {
            name: "disable_integrations".to_owned()
        }
    );
}

#[test]
fn header_and_body_conflict_is_refused() {
    let body = json!({ "disable_integrations": [id(1).to_string()] });
    let conflict = parse_controls(&header(&id(2).to_string()), Some(&body)).unwrap_err();
    assert_eq!(
        conflict,
        ControlError::Conflict {
            name: "disable_integrations".to_owned()
        }
    );
}

#[test]
fn header_and_body_that_name_the_same_set_in_another_order_agree() {
    let body = json!({ "disable_integrations": [id(1).to_string(), "no-log"] });
    let value = format!("no-log,{}", id(1));
    let parsed = parse_controls(&header(&value), Some(&body)).unwrap();
    assert!(parsed.disable_integrations.no_log);
    assert_eq!(parsed.disable_integrations.ids.len(), 1);
}

#[test]
fn request_disable_is_off_by_default_and_a_child_can_only_tighten_it() {
    assert!(!LoggingPolicy::default().allow_request_disable);
    for (parent, child) in [(false, false), (false, true), (true, false), (true, true)] {
        let merged = merge(
            &LoggingPolicy {
                allow_request_disable: parent,
                ..LoggingPolicy::default()
            },
            &LoggingPolicy {
                allow_request_disable: child,
                ..LoggingPolicy::default()
            },
        );
        assert_eq!(merged.allow_request_disable, parent && child);
    }
}

#[test]
fn a_policy_document_without_the_field_reads_as_not_allowed() {
    let policy: LoggingPolicy = serde_json::from_value(json!({ "content": "none" })).unwrap();
    assert!(!policy.allow_request_disable);
    let allowed: LoggingPolicy =
        serde_json::from_value(json!({ "allow_request_disable": true })).unwrap();
    assert!(allowed.allow_request_disable);
}
