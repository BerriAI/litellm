use std::sync::Arc;
use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_infra_cloud_auth::aws::AwsAuth;
use litellm_ports::mcp::{RequestSigner, SignError};

use super::AuthBuildError;

/// Signs every upstream request with SigV4, with a timestamp taken per request.
#[derive(Debug)]
pub struct SigV4Signer {
    aws: Arc<AwsAuth>,
    region: String,
    service: String,
}

impl SigV4Signer {
    pub fn new(
        aws: Arc<AwsAuth>,
        region: &str,
        service: &str,
    ) -> Result<SigV4Signer, AuthBuildError> {
        if !litellm_infra_cloud_auth::aws::is_valid_region(region) || service.is_empty() {
            return Err(AuthBuildError::InvalidHeader);
        }
        Ok(SigV4Signer {
            aws,
            region: region.to_owned(),
            service: service.to_owned(),
        })
    }

    pub async fn sign_at(
        &self,
        req: &mut http::Request<Bytes>,
        at: SystemTime,
    ) -> Result<(), SignError> {
        self.aws
            .sign(req, &self.service, &self.region, at)
            .await
            .map_err(|_| SignError)
    }
}

impl RequestSigner for SigV4Signer {
    fn identity(&self) -> String {
        format!("sigv4:{}:{}:{:?}", self.region, self.service, self.aws)
    }

    fn sign<'a>(
        &'a self,
        req: &'a mut http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<(), SignError>> {
        Box::pin(self.sign_at(req, SystemTime::now()))
    }
}
