use litellm_client::{ClientBuilder, ClientError, WriteOptions};
use serde_json::Value;

use super::fixture::{TlsServer, self_signed};

async fn get(client: &litellm_client::Client) -> Result<Value, ClientError> {
    client
        .request_json(
            http::Method::GET,
            "/",
            None::<&()>,
            &WriteOptions::default(),
        )
        .await
}

// The client reads no environment and has no option that turns verification off, so a server
// whose certificate no trusted CA signed fails by default and with an unrelated CA bundle.
#[tokio::test]
async fn invalid_certificate_fails_regardless_of_env_and_options() {
    let server = TlsServer::start().await;
    let default = ClientBuilder::new(server.url()).build().unwrap();
    assert!(matches!(
        get(&default).await,
        Err(ClientError::Transport(_))
    ));

    let unrelated = self_signed().cert.pem();
    let with_other_ca = ClientBuilder::new(server.url())
        .ca_bundle_pem(unrelated.into_bytes())
        .build()
        .unwrap();
    assert!(matches!(
        get(&with_other_ca).await,
        Err(ClientError::Transport(_))
    ));
}

#[tokio::test]
async fn ca_bundle_adds_trust_and_wrong_ca_still_fails() {
    let server = TlsServer::start().await;
    let trusting = ClientBuilder::new(server.url())
        .ca_bundle_pem(server.ca_pem.clone().into_bytes())
        .build()
        .unwrap();
    assert_eq!(get(&trusting).await.unwrap()["ok"], true);

    let wrong = ClientBuilder::new(server.url())
        .ca_bundle_pem(self_signed().cert.pem().into_bytes())
        .build()
        .unwrap();
    assert!(get(&wrong).await.is_err());
}

#[test]
fn a_bundle_without_certificates_is_rejected() {
    let result = ClientBuilder::new(url::Url::parse("https://gateway.example.test").unwrap())
        .ca_bundle_pem(b"not a certificate".to_vec())
        .build();
    assert!(matches!(result, Err(ClientError::InvalidCaBundle)));
}
