//! The `AwsCredentials` port over `AwsAuth`: SigV4 signing of a Bedrock request, and the same
//! identity's keys for the bidirectional stream that signs its own messages.

use std::sync::Arc;
use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_infra_cloud_auth::aws::AwsAuth;
use litellm_ports::provider::{AwsCredentials, AwsSessionKeys, SigningError};

/// Signs with the credentials of one `AwsAuth` (static keys, default chain or assumed role).
pub struct SigV4Signer {
    auth: Arc<AwsAuth>,
}

impl SigV4Signer {
    pub fn new(auth: Arc<AwsAuth>) -> SigV4Signer {
        SigV4Signer { auth }
    }
}

impl AwsCredentials for SigV4Signer {
    fn sign<'a>(
        &'a self,
        req: &'a mut http::Request<Bytes>,
        service: &'a str,
        region: &'a str,
        at: SystemTime,
    ) -> BoxFuture<'a, Result<(), SigningError>> {
        Box::pin(async move {
            self.auth
                .sign(req, service, region, at)
                .await
                .map_err(|error| SigningError(error.to_string()))
        })
    }

    fn session_keys(&self) -> BoxFuture<'_, Result<AwsSessionKeys, SigningError>> {
        Box::pin(async move {
            self.auth
                .session_keys()
                .await
                .map_err(|error| SigningError(error.to_string()))
        })
    }
}
