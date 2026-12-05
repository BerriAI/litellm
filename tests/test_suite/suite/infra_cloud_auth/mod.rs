mod aws;
mod azure;
mod cache;
mod gcp;
mod identity;
mod p5_device_flow;
mod p5_oci;
mod p5_token_providers;
mod personal_origins;
mod rds;
mod workload_identity;

use std::time::SystemTime;

use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_util::secret::SecretValue;

/// The access key pair of the AWS Signature V4 official test suite
/// (https://docs.aws.amazon.com/general/latest/gr/signature-v4-test-suite.html).
pub(crate) const SUITE_ACCESS_KEY: &str = "AKIDEXAMPLE";
pub(crate) const SUITE_SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";

/// `20150830T123600Z`, the signing time of the test suite requests.
pub(crate) fn suite_time() -> SystemTime {
    "2015-08-30T12:36:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .into()
}

pub(crate) fn suite_auth(region: &str, session_token: Option<&str>) -> AwsAuth {
    AwsAuth::new(AwsAuthConfig {
        region: region.to_owned(),
        static_keys: Some((
            SUITE_ACCESS_KEY.to_owned(),
            SecretValue::new(SUITE_SECRET_KEY),
            session_token.map(SecretValue::new),
        )),
        role_arn: None,
        external_id: None,
    })
    .unwrap()
}
