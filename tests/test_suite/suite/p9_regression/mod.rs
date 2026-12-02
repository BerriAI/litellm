//! Cross-feature regressions of the platform features (plan P9 Task 55; design §8.23 common
//! conventions and §8.24.8 sub-call billing). Each file takes one review-focus family across the
//! features together: what a single feature test cannot show is that the property holds for every
//! feature at once, over the same rigs.
//!
//! Where a property of one feature is already pinned by that feature's own test, the matrix names
//! that test as a [`Cited`] row and checks that it still exists in its source file, so a renamed
//! or deleted test breaks the matrix instead of leaving a silent hole.

mod cancel_matrix;
mod resource_caps;
mod secret_canaries;
mod subcall_cost;
mod tenant_isolation;

use litellm_test_suite::canary::CanarySet;

/// A property of one feature that its own test pins: the feature family, the file below
/// `tests/test_suite/suite` and the test function in it.
pub(crate) struct Cited {
    pub(crate) family: &'static str,
    pub(crate) file: &'static str,
    pub(crate) test: &'static str,
}

/// Panics unless every cited test is still defined in its file.
pub(crate) fn assert_cited(rows: &[Cited]) {
    let root = litellm_test_suite::workspace_root().join("tests/test_suite/suite");
    for row in rows {
        let path = root.join(row.file);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{}: {} is unreadable: {error}", row.family, row.file));
        let defined = source.contains(&format!("fn {}(", row.test));
        assert!(
            defined,
            "{}: `{}` is no longer defined in {}",
            row.family, row.test, row.file
        );
    }
}

#[test]
fn canaries_are_unique_per_label_and_found_by_label() {
    let set = CanarySet::new(&["credential", "static_header"]);
    assert_ne!(set.value("credential"), set.value("static_header"));
    let text = format!("a {} b", set.value("static_header"));
    assert_eq!(set.labels_in(&text), ["static_header"]);
    assert!(set.labels_in("nothing here").is_empty());
    let again = CanarySet::new(&["credential"]);
    assert_ne!(set.value("credential"), again.value("credential"));
}

#[test]
#[should_panic(expected = "appears in the sink `logs`")]
fn a_leak_is_reported_by_label_and_sink_without_the_value() {
    let set = CanarySet::new(&["credential"]);
    let leaked = format!("token={}", set.value("credential"));
    set.assert_absent("logs", &leaked);
}

#[test]
fn a_cited_test_that_does_not_exist_fails_the_matrix() {
    let missing = std::panic::catch_unwind(|| {
        assert_cited(&[Cited {
            family: "x",
            file: "p9_regression/mod.rs",
            test: "no_such_test_anywhere",
        }]);
    });
    assert!(missing.is_err());
    assert_cited(&[Cited {
        family: "x",
        file: "p9_regression/mod.rs",
        test: "canaries_are_unique_per_label_and_found_by_label",
    }]);
}
