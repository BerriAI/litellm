//! Token providers against a real identity service (plan P5 Task 14, E-LIVE-1): the exchange of
//! a client secret, an API key or a signed assertion for an access token, with the service's own
//! bytes. Without the variables the cases are skipped and recorded in `skipped.tsv`; the
//! acceptance rows stay "implementing" until they run.

use litellm_test_suite::live;

const SAP: &str = "e2e::p5_token_live::sap";
const GIGACHAT: &str = "e2e::p5_token_live::gigachat";
const DATABRICKS_M2M: &str = "e2e::p5_token_live::databricks_m2m";
const IBM_IAM: &str = "e2e::p5_token_live::ibm_iam";

fn pending(case: &str) -> ! {
    panic!(
        "{case}: the live provider path is not wired yet (the provider family task that registers the token source)"
    )
}

#[tokio::test]
async fn sap() {
    let Some(_env) = live::require(
        SAP,
        &[
            "LITELLM_TEST_SAP_TOKEN_URL",
            "LITELLM_TEST_SAP_CLIENT_ID",
            "LITELLM_TEST_SAP_CLIENT_SECRET",
        ],
    )
    .unwrap() else {
        return;
    };
    pending(SAP)
}

#[tokio::test]
async fn gigachat() {
    let Some(_env) = live::require(
        GIGACHAT,
        &[
            "LITELLM_TEST_GIGACHAT_CLIENT_ID",
            "LITELLM_TEST_GIGACHAT_CLIENT_SECRET",
        ],
    )
    .unwrap() else {
        return;
    };
    pending(GIGACHAT)
}

#[tokio::test]
async fn databricks_m2m() {
    let Some(_env) = live::require(
        DATABRICKS_M2M,
        &[
            "LITELLM_TEST_DATABRICKS_HOST",
            "LITELLM_TEST_DATABRICKS_CLIENT_ID",
            "LITELLM_TEST_DATABRICKS_CLIENT_SECRET",
        ],
    )
    .unwrap() else {
        return;
    };
    pending(DATABRICKS_M2M)
}

#[tokio::test]
async fn ibm_iam() {
    let Some(_env) = live::require(IBM_IAM, &["LITELLM_TEST_IBM_IAM_API_KEY"]).unwrap() else {
        return;
    };
    pending(IBM_IAM)
}
