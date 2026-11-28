//! OCI request signing against the real service (plan P5 Task 15, E-LIVE-1). Without the
//! variables the case is skipped and recorded in `skipped.tsv`; the acceptance row stays
//! "implementing" until it runs.

use litellm_test_suite::live;

const TEST: &str = "e2e::p5_oci_live::chat_roundtrip";

#[tokio::test]
async fn chat_roundtrip() {
    let Some(_env) = live::require(
        TEST,
        &[
            "LITELLM_TEST_OCI_TENANCY_OCID",
            "LITELLM_TEST_OCI_USER_OCID",
            "LITELLM_TEST_OCI_FINGERPRINT",
            "LITELLM_TEST_OCI_PRIVATE_KEY_PEM",
            "LITELLM_TEST_OCI_COMPARTMENT_ID",
        ],
    )
    .unwrap() else {
        return;
    };
    panic!("{TEST}: the live provider path is not wired yet (the oci adapter task)");
}
