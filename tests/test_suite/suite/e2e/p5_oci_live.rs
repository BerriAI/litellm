//! OCI request signing against the real service (plan P5 Task 15, E-LIVE-1): one chat round trip
//! to OCI Generative AI, signed with the API key by the identity the gateway's OCI token source
//! builds (`CloudIdentities::oci`). Without the variables the case is skipped and recorded in
//! `skipped.tsv`; the acceptance row stays "implementing" until it runs.
//!
//! `LITELLM_TEST_OCI_MODEL` names an on-demand model of the GENERIC API format (for example a
//! Meta Llama model); Cohere models take the COHERE format, which this case does not send.

use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_http::TlsProfile;
use litellm_ports::provider::OciSigner;
use litellm_test_suite::live;
use litellm_util::secret::SecretValue;
use serde_json::json;

use super::p5_token_live::{PROMPT, assert_answered, post_json, send};

const TEST: &str = "e2e::p5_oci_live::chat_roundtrip";
/// The API version of OCI Generative AI inference (reference `oci/common_utils.py`).
const OCI_API_VERSION: &str = "20231130";

#[tokio::test]
async fn chat_roundtrip() {
    let Some(env) = live::require(
        TEST,
        &[
            "LITELLM_TEST_OCI_TENANCY_OCID",
            "LITELLM_TEST_OCI_USER_OCID",
            "LITELLM_TEST_OCI_FINGERPRINT",
            "LITELLM_TEST_OCI_PRIVATE_KEY_PEM",
            "LITELLM_TEST_OCI_COMPARTMENT_ID",
            "LITELLM_TEST_OCI_REGION",
            "LITELLM_TEST_OCI_MODEL",
        ],
    )
    .unwrap() else {
        return;
    };
    let signer = CloudIdentities::new()
        .oci(
            &env["LITELLM_TEST_OCI_TENANCY_OCID"],
            &env["LITELLM_TEST_OCI_USER_OCID"],
            &env["LITELLM_TEST_OCI_FINGERPRINT"],
            &SecretValue::new(env["LITELLM_TEST_OCI_PRIVATE_KEY_PEM"].clone()),
        )
        .unwrap();
    // The chat action with the GENERIC request shape (reference `oci/chat/transformation.py`
    // and `oci/chat/generic.py`).
    let url = format!(
        "https://inference.generativeai.{}.oci.oraclecloud.com/{OCI_API_VERSION}/actions/chat",
        env["LITELLM_TEST_OCI_REGION"]
    );
    let body = json!({
        "compartmentId": env["LITELLM_TEST_OCI_COMPARTMENT_ID"],
        "servingMode": { "servingType": "ON_DEMAND", "modelId": env["LITELLM_TEST_OCI_MODEL"] },
        "chatRequest": {
            "apiFormat": "GENERIC",
            "messages": [{ "role": "USER", "content": [{ "type": "TEXT", "text": PROMPT }] }],
            "maxTokens": 16
        }
    });
    let mut request = post_json(&url, &[], &body);
    signer.sign(&mut request).unwrap();
    let (status, reply) = send(TEST, request, TlsProfile::Default).await;
    assert_answered(
        TEST,
        status,
        &reply,
        "/chatResponse/choices/0/message/content/0/text",
    );
}
