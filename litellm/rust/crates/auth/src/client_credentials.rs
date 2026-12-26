//! The OAuth 2.0 client credentials exchange as Python's providers run it, through `requests`: a
//! form POST with the client's id and secret as basic auth, whose answer is a bearer.

use std::{sync::Arc, time::Duration};

use litellm_env::process_environment;
use litellm_http::{
    ClientVariant, HttpClientConfig, HttpClientPool, Verify,
    media::PublicDnsResolver,
    requests_env::{ca_bundle, proxies_for, requests_proxy},
};
use litellm_secret_value::SecretValue;
use serde::Deserialize;
use url::Url;

const TIMEOUT: Duration = Duration::from_secs(30);
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);
/// The status Python gives an exchange that got no answer.
const NO_ANSWER: u16 = 500;

/// One client's exchange: where it asks for a token and as whom.
#[derive(Clone, Debug)]
pub struct ClientCredentials {
    pub token_url: String,
    pub client_id: String,
    pub client_secret: SecretValue,
    pub scope: &'static str,
}

/// An exchange that yielded no token, with the token endpoint's status and answer.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ExchangeFailure {
    pub status: u16,
    pub message: String,
}

impl ExchangeFailure {
    fn unanswered(error: impl std::error::Error + 'static) -> Self {
        Self {
            status: NO_ANSWER,
            message: litellm_error::Report::new(&error).to_string(),
        }
    }
}

#[derive(Deserialize)]
struct Granted {
    access_token: String,
}

type ReadEnvironment = Arc<dyn Fn() -> Vec<(String, String)> + Send + Sync>;

/// Runs exchanges over pooled connections, reading the proxy and CA bundle from the environment
/// on each one as `requests` does. A token is used for the call that asked for it only.
#[derive(Clone)]
pub struct ClientCredentialsService {
    pool: Arc<HttpClientPool>,
    environment: ReadEnvironment,
}

impl Default for ClientCredentialsService {
    fn default() -> Self {
        Self::new(Arc::new(process_environment))
    }
}

impl ClientCredentialsService {
    pub fn new(environment: ReadEnvironment) -> Self {
        Self {
            pool: Arc::new(HttpClientPool::new(Arc::new(PublicDnsResolver))),
            environment,
        }
    }

    pub async fn exchange(
        &self,
        credentials: &ClientCredentials,
    ) -> Result<SecretValue, ExchangeFailure> {
        let url = Url::parse(&credentials.token_url).map_err(ExchangeFailure::unanswered)?;
        let client = self.client(&url)?;
        let response = client
            .request(reqwest::Method::POST, url)
            .basic_auth(
                &credentials.client_id,
                Some(credentials.client_secret.expose()),
            )
            .form(&[
                ("grant_type", "client_credentials"),
                ("scope", credentials.scope),
            ])
            .timeout(TIMEOUT)
            .send()
            .await
            .map_err(ExchangeFailure::unanswered)?;
        let status = response.status().as_u16();
        let answer = response.text().await.map_err(ExchangeFailure::unanswered)?;
        if status != 200 {
            return Err(ExchangeFailure {
                status,
                message: answer,
            });
        }
        let granted: Granted =
            serde_json::from_str(&answer).map_err(ExchangeFailure::unanswered)?;
        Ok(SecretValue::new(granted.access_token))
    }

    fn client(&self, url: &Url) -> Result<litellm_http::Client, ExchangeFailure> {
        let environment = (self.environment)();
        let verify = ca_bundle(&environment)
            .map_err(ExchangeFailure::unanswered)?
            .map_or(Verify::BuiltInRoots, Verify::CaBundle);
        let config = HttpClientConfig {
            verify,
            client_certificate: None,
            key_exchange_group: None,
            tls12_cipher_suites: None,
            force_ipv4: false,
            http2: false,
            user_agent: None,
            proxies: proxies_for(url, requests_proxy(&environment, url)),
            connect_timeout: TIMEOUT,
            tcp_keepalive: None,
            pool_idle_timeout: POOL_IDLE_TIMEOUT,
        };
        self.pool
            .client(&config, ClientVariant::Provider)
            .map_err(ExchangeFailure::unanswered)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{basic_auth, body_string, method, path},
    };

    use super::*;

    fn credentials(server: &MockServer) -> ClientCredentials {
        ClientCredentials {
            token_url: format!("{}/oidc/v1/token", server.uri()),
            client_id: "client".into(),
            client_secret: SecretValue::new("hidden"),
            scope: "all-apis",
        }
    }

    fn service() -> ClientCredentialsService {
        ClientCredentialsService::new(Arc::new(Vec::new))
    }

    async fn answering(response: ResponseTemplate, calls: u64) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oidc/v1/token"))
            .and(basic_auth("client", "hidden"))
            .and(body_string("grant_type=client_credentials&scope=all-apis"))
            .respond_with(response)
            .expect(calls)
            .mount(&server)
            .await;
        server
    }

    #[rstest]
    #[tokio::test]
    async fn every_exchange_asks_for_its_own_token() {
        let granted = serde_json::json!({"access_token": "granted", "expires_in": 3600});
        let server = answering(ResponseTemplate::new(200).set_body_json(granted), 2).await;
        let service = service();
        for _ in 0..2 {
            let token = service.exchange(&credentials(&server)).await.unwrap();
            assert_eq!(token.expose(), "granted");
        }
    }

    #[rstest]
    #[case::refused(401)]
    #[case::accepted_without_a_token(202)]
    #[tokio::test]
    async fn any_status_but_ok_is_reported_with_its_answer(#[case] status: u16) {
        let server = answering(ResponseTemplate::new(status).set_body_string("no"), 1).await;
        assert_eq!(
            service().exchange(&credentials(&server)).await.unwrap_err(),
            ExchangeFailure {
                status,
                message: "no".into()
            }
        );
    }

    #[rstest]
    #[case::unparsable_url("not a url")]
    #[case::unreachable("http://127.0.0.1:1/token")]
    #[tokio::test]
    async fn an_exchange_without_an_answer_is_a_server_error(#[case] token_url: &str) {
        let failure = service()
            .exchange(&ClientCredentials {
                token_url: token_url.into(),
                client_id: "client".into(),
                client_secret: SecretValue::new("hidden"),
                scope: "all-apis",
            })
            .await
            .unwrap_err();
        assert_eq!(failure.status, NO_ANSWER);
    }
}
