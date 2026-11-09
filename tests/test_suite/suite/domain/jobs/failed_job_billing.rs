//! How a failed video job, a cut fine-tuning job and a clip are settled and bounded (plan P4
//! Task 19; design §8.18.3 D).

use std::num::NonZeroU64;

use litellm_domain::billing::SettlementBasis;
use litellm_domain::jobs::billing::{
    UndeclaredFailedJobBilling, failed_basis, partial_training_tokens, training_tokens_bound,
    video_resolution, video_seconds,
};
use litellm_domain::router::policy::FailedJobBilling;

#[test]
fn failed_job_billing_maps_each_declaration_and_never_defaults() {
    assert_eq!(
        failed_basis(Some(FailedJobBilling::Charged)),
        Ok(SettlementBasis::Authoritative)
    );
    assert_eq!(
        failed_basis(Some(FailedJobBilling::Free)),
        Ok(SettlementBasis::ProvenZero)
    );
    assert_eq!(failed_basis(None), Err(UndeclaredFailedJobBilling));
}

#[test]
fn training_bound_is_tokens_per_epoch_times_epochs() {
    let one = NonZeroU64::MIN;
    let four = NonZeroU64::new(4).unwrap();
    assert_eq!(training_tokens_bound(1_000, one, 3), Some(3_000));
    assert_eq!(training_tokens_bound(1_001, four, 2), Some(502));
    assert_eq!(training_tokens_bound(0, one, 5), Some(0));
    assert_eq!(training_tokens_bound(u64::MAX, one, 2), None);
}

#[test]
fn partial_training_rounds_up_and_clamps_to_the_epochs() {
    assert_eq!(partial_training_tokens(3_000, 1, 3), Some(1_000));
    assert_eq!(
        partial_training_tokens(1_000, 1, 3),
        Some(334),
        "a share is rounded up, never down"
    );
    assert_eq!(partial_training_tokens(3_000, 0, 3), Some(0));
    assert_eq!(
        partial_training_tokens(3_000, 9, 3),
        Some(3_000),
        "more epochs than the job had cannot exceed the bound"
    );
    assert_eq!(partial_training_tokens(3_000, 1, 0), None);
    assert_eq!(
        partial_training_tokens(u64::MAX, u64::MAX, u64::MAX),
        Some(u64::MAX)
    );
}

#[test]
fn video_size_is_priced_by_its_shorter_side() {
    for (size, label) in [
        ("1280x720", Some("720p")),
        ("720x1280", Some("720p")),
        ("1792x1024", Some("1024p")),
        ("854x480", Some("480p")),
        ("", None),
        ("720p", None),
        ("0x720", None),
        ("1280x", None),
        ("x720", None),
        ("-1280x720", None),
        ("1280x720x3", None),
        ("123456x720", None),
        ("12.5x720", None),
    ] {
        assert_eq!(video_resolution(size).as_deref(), label, "{size:?}");
    }
}

#[test]
fn video_seconds_are_whole_numbers_within_the_cap() {
    for (text, max, expected) in [
        ("4", 20, Some(4)),
        ("20", 20, Some(20)),
        ("21", 20, None),
        ("0", 20, None),
        ("", 20, None),
        ("-4", 20, None),
        ("4.5", 20, None),
        (" 4", 20, None),
        ("00004", 20, None),
        ("99999", 100_000, None),
    ] {
        assert_eq!(video_seconds(text, max), expected, "{text:?}");
    }
}
