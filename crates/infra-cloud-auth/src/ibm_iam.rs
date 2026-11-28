//! IBM Cloud IAM access tokens from an API key. The endpoint is IBM's and fixed: neither the
//! credential nor the tenant names a host, so a stored key can only ever be sent to IBM.

use litellm_util::secret::SecretValue;
use url::Url;

use crate::CloudAuthError;
use crate::cache::TokenCache;
use crate::token_http::{TokenEgress, form_body, form_request, token_error};

pub const IBM_IAM_ENDPOINT: &str = "https://iam.cloud.ibm.com/identity/token";
const GRANT_TYPE: &str = "urn:ibm:params:oauth:grant-type:apikey";

pub struct IbmIamAuth {
    egress: TokenEgress,
    api_key: SecretValue,
    cache: TokenCache<SecretValue>,
}

impl std::fmt::Debug for IbmIamAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IbmIamAuth").finish_non_exhaustive()
    }
}

impl IbmIamAuth {
    pub fn new(egress: TokenEgress, api_key: SecretValue) -> IbmIamAuth {
        IbmIamAuth {
            egress,
            api_key,
            cache: TokenCache::new(),
        }
    }

    pub fn request(&self) -> Result<http::Request<bytes::Bytes>, CloudAuthError> {
        let endpoint = Url::parse(IBM_IAM_ENDPOINT)
            .map_err(|_| token_error("the token endpoint is not a url"))?;
        form_request(
            &endpoint,
            None,
            form_body(&[
                ("grant_type", GRANT_TYPE),
                ("apikey", self.api_key.expose()),
            ]),
        )
    }

    pub async fn token(&self) -> Result<SecretValue, CloudAuthError> {
        self.cache
            .get_or_refresh(|| async { self.egress.fetch("ibm_iam", self.request()?).await })
            .await
    }
}
