//! The vocabulary of `audit_log.action` (plan P10 Task 5b, D9).

use std::collections::BTreeSet;

use litellm_domain::admin::AuditAction;

#[test]
fn names_are_unique_dotted_lowercase_and_round_trip() {
    let mut seen = BTreeSet::new();
    for action in AuditAction::ALL {
        let name = action.as_str();
        let (subject, verb) = name.split_once('.').expect("<subject>.<verb>");
        for part in [subject, verb] {
            assert!(
                !part.is_empty()
                    && part
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit()),
                "{name}"
            );
        }
        assert!(!verb.contains('.'), "{name}: one dot");
        assert!(seen.insert(name), "{name} is declared twice");
        assert_eq!(name.parse::<AuditAction>(), Ok(*action));
    }
    assert!("team.explode".parse::<AuditAction>().is_err());
    assert!("".parse::<AuditAction>().is_err());
}

#[test]
fn names_cover_the_alerting_admin_audit_mapping() {
    // The strings `domain::alerting::events::admin_audit_type` matches on.
    for name in [
        "team.create",
        "team.delete",
        "team.update",
        "user.create",
        "user.disable",
        "user.update",
        "user.delete",
        "deployment.create",
        "model_group.create",
        "master_key.break_glass",
    ] {
        assert!(name.parse::<AuditAction>().is_ok(), "{name}");
    }
}
