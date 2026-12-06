//! Workload identity federation identities of stored credentials (design §7.3.5, E-P5T14-6):
//! the host's identity JWT is exchanged at the provider's fixed endpoint and the token is kept by
//! one shared identity per federation. The fixed endpoints are reached through a local CONNECT
//! proxy that terminates TLS with a certificate for the providers' own token hosts, so the request
//! leaves the gateway exactly as built; the replies claim nothing about the providers' bytes (live
//! acceptance is the `e2e::p5_token_live` debt).

use std::sync::{Arc, Mutex, PoisonError};

use litellm_domain::credential::{WorkloadIdentityPayload, WorkloadProvider};
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_cloud_auth::workload_identity::{
    FederationRefusal, FederationTarget, federation_for,
};
use litellm_infra_http::{Egress, HttpClients, HttpConfig, TrustRoots, UrlPolicy};
use litellm_infra_providers_anthropic::PROVIDER_ID as ANTHROPIC_ID;
use litellm_infra_providers_openai::OPENAI_ID;
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;
use url::Url;

const JWT: &str = "eyJhbGciOiJSUzI1NiJ9.host-identity-claims.signature";
const TOKEN_HOSTS: [&str; 2] = ["api.anthropic.com", "auth.openai.com"];

/// One token request as it arrived: the CONNECT target, the request line and the JSON body.
#[derive(Debug, Clone)]
struct Exchange {
    tunnel: String,
    request_line: String,
    body: serde_json::Value,
}

/// A CONNECT proxy standing in for the providers' token hosts: it opens the tunnel, terminates TLS
/// with a certificate for [`TOKEN_HOSTS`] and answers each token request with `status` and a
/// fresh token `wif-token-<n>`.
struct FederationEndpoint {
    proxy: Url,
    ca_pem: String,
    exchanges: Arc<Mutex<Vec<Exchange>>>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for FederationEndpoint {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn read_head<S: AsyncRead + Unpin>(stream: &mut S, seen: &mut Vec<u8>) -> Option<usize> {
    let mut buffer = [0u8; 4096];
    loop {
        if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
            return Some(end + 4);
        }
        match stream.read(&mut buffer).await {
            Ok(0) | Err(_) => return None,
            Ok(n) => seen.extend_from_slice(&buffer[..n]),
        }
    }
}

fn content_length(head: &str) -> usize {
    head.lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse().ok())
        .unwrap_or(0)
}

async fn serve_token<S: AsyncRead + AsyncWrite + Unpin>(
    mut tls: S,
    tunnel: String,
    status: u16,
    exchanges: Arc<Mutex<Vec<Exchange>>>,
) {
    let mut seen = Vec::new();
    let Some(head_end) = read_head(&mut tls, &mut seen).await else {
        return;
    };
    let head = String::from_utf8_lossy(&seen[..head_end]).into_owned();
    let length = content_length(&head);
    let mut buffer = [0u8; 4096];
    while seen.len() < head_end + length {
        match tls.read(&mut buffer).await {
            Ok(0) | Err(_) => return,
            Ok(n) => seen.extend_from_slice(&buffer[..n]),
        }
    }
    let body = serde_json::from_slice(&seen[head_end..head_end + length])
        .unwrap_or(serde_json::Value::Null);
    let number = {
        let mut exchanges = exchanges.lock().unwrap_or_else(PoisonError::into_inner);
        exchanges.push(Exchange {
            tunnel,
            request_line: head.lines().next().unwrap_or_default().to_owned(),
            body,
        });
        exchanges.len()
    };
    let reply = if status == 200 {
        format!(
            "{{\"access_token\":\"wif-token-{number}\",\"token_type\":\"Bearer\",\"expires_in\":3600}}"
        )
    } else {
        "{\"error\":\"invalid_grant\"}".to_owned()
    };
    let response = format!(
        "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
        reply.len()
    );
    if tls.write_all(response.as_bytes()).await.is_ok() && tls.shutdown().await.is_err() {
        eprintln!("federation endpoint: shutdown failed");
    }
}

impl FederationEndpoint {
    async fn start(status: u16) -> FederationEndpoint {
        let issued = rcgen::generate_simple_self_signed(
            TOKEN_HOSTS
                .iter()
                .map(|host| (*host).to_owned())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let key =
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(issued.signing_key.serialize_der()));
        let config =
            ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(vec![CertificateDer::from(issued.cert.der().to_vec())], key)
                .unwrap();
        let acceptor = TlsAcceptor::from(Arc::new(config));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let exchanges = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&exchanges);
        let task = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let acceptor = acceptor.clone();
                let recorded = Arc::clone(&recorded);
                tokio::spawn(async move {
                    let mut seen = Vec::new();
                    let Some(head_end) = read_head(&mut stream, &mut seen).await else {
                        return;
                    };
                    let head = String::from_utf8_lossy(&seen[..head_end]).into_owned();
                    let Some(tunnel) = head
                        .lines()
                        .next()
                        .and_then(|line| line.strip_prefix("CONNECT "))
                        .and_then(|rest| rest.split_whitespace().next())
                        .map(str::to_owned)
                    else {
                        return;
                    };
                    if stream
                        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                        .await
                        .is_err()
                    {
                        return;
                    }
                    let Ok(tls) = acceptor.accept(stream).await else {
                        return;
                    };
                    serve_token(tls, tunnel, status, recorded).await;
                });
            }
        });
        FederationEndpoint {
            proxy: Url::parse(&format!("http://127.0.0.1:{port}")).unwrap(),
            ca_pem: issued.cert.pem(),
            exchanges,
            task,
        }
    }

    /// The token egress of a gateway whose outbound proxy is this endpoint, trusting its
    /// certificate for the providers' token hosts.
    fn egress(&self) -> TokenEgress {
        let clients = HttpClients::new(HttpConfig {
            proxy: Some(self.proxy.clone()),
            ..HttpConfig::default()
        })
        .unwrap();
        let roots = TrustRoots::from_pem(self.ca_pem.as_bytes()).unwrap();
        TokenEgress::new(clients, UrlPolicy::public_only(), Egress::Configured)
            .with_trust_roots(Arc::new(roots))
    }

    fn exchanges(&self) -> Vec<Exchange> {
        self.exchanges
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

fn identity_file(name: &str) -> std::path::PathBuf {
    let dir = litellm_test_suite::workspace_root().join("dist/test_workload_identity_federation");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, format!("{JWT}\n")).unwrap();
    path
}

fn anthropic_target(service_account_id: &str) -> FederationTarget {
    FederationTarget::Anthropic {
        federation_rule_id: "fdrl_1".to_owned(),
        organization_id: "org-uuid-1".to_owned(),
        service_account_id: service_account_id.to_owned(),
        workspace_id: None,
    }
}

#[tokio::test]
async fn anthropic_federation_exchanges_the_host_jwt_at_the_fixed_endpoint_and_reuses_the_token() {
    let endpoint = FederationEndpoint::start(200).await;
    let egress = endpoint.egress();
    let identities = CloudIdentities::new();
    let path = identity_file("anthropic.jwt");

    let first = identities
        .workload_identity(&egress, anthropic_target("svac_1"), &path)
        .unwrap();
    assert_eq!(first.token().await.unwrap().expose(), "wif-token-1");
    let again = identities
        .workload_identity(&egress, anthropic_target("svac_1"), &path)
        .unwrap();
    assert!(
        Arc::ptr_eq(&first, &again),
        "one federation keeps one identity"
    );
    assert_eq!(again.token().await.unwrap().expose(), "wif-token-1");

    let exchanges = endpoint.exchanges();
    assert_eq!(
        exchanges.len(),
        1,
        "the cached token is not exchanged again"
    );
    assert_eq!(exchanges[0].tunnel, "api.anthropic.com:443");
    assert!(
        exchanges[0]
            .request_line
            .starts_with("POST /v1/oauth/token "),
        "{}",
        exchanges[0].request_line
    );
    assert_eq!(
        exchanges[0].body,
        serde_json::json!({
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": JWT,
            "federation_rule_id": "fdrl_1",
            "organization_id": "org-uuid-1",
            "service_account_id": "svac_1",
        })
    );
}

#[tokio::test]
async fn openai_federation_exchanges_the_host_jwt_at_the_fixed_endpoint() {
    let endpoint = FederationEndpoint::start(200).await;
    let identities = CloudIdentities::new();
    let target = FederationTarget::Openai {
        identity_provider_id: "idp_1".to_owned(),
        service_account_id: "sa_1".to_owned(),
    };
    let auth = identities
        .workload_identity(&endpoint.egress(), target, &identity_file("openai.jwt"))
        .unwrap();
    assert_eq!(auth.token().await.unwrap().expose(), "wif-token-1");

    let exchanges = endpoint.exchanges();
    assert_eq!(exchanges.len(), 1);
    assert_eq!(exchanges[0].tunnel, "auth.openai.com:443");
    assert!(
        exchanges[0].request_line.starts_with("POST /oauth/token "),
        "{}",
        exchanges[0].request_line
    );
    assert_eq!(
        exchanges[0].body,
        serde_json::json!({
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "subject_token": JWT,
            "identity_provider_id": "idp_1",
            "service_account_id": "sa_1",
        })
    );
}

#[tokio::test]
async fn another_federation_or_token_file_is_a_separate_identity_with_its_own_token() {
    let endpoint = FederationEndpoint::start(200).await;
    let egress = endpoint.egress();
    let identities = CloudIdentities::new();
    let path = identity_file("separate.jwt");
    let other_path = identity_file("separate_other.jwt");

    let first = identities
        .workload_identity(&egress, anthropic_target("svac_1"), &path)
        .unwrap();
    let other_account = identities
        .workload_identity(&egress, anthropic_target("svac_2"), &path)
        .unwrap();
    let other_file = identities
        .workload_identity(&egress, anthropic_target("svac_1"), &other_path)
        .unwrap();
    assert!(!Arc::ptr_eq(&first, &other_account));
    assert!(!Arc::ptr_eq(&first, &other_file));

    let mut tokens = vec![
        first.token().await.unwrap().expose().to_owned(),
        other_account.token().await.unwrap().expose().to_owned(),
        other_file.token().await.unwrap().expose().to_owned(),
    ];
    tokens.sort();
    tokens.dedup();
    assert_eq!(tokens.len(), 3, "no identity serves another's token");
    assert_eq!(endpoint.exchanges().len(), 3);
}

#[tokio::test]
async fn a_refused_exchange_fails_closed_and_the_error_carries_no_jwt() {
    let endpoint = FederationEndpoint::start(401).await;
    let identities = CloudIdentities::new();
    let auth = identities
        .workload_identity(
            &endpoint.egress(),
            anthropic_target("svac_1"),
            &identity_file("refused.jwt"),
        )
        .unwrap();
    let error = auth.token().await.unwrap_err().to_string();
    assert!(!error.contains(JWT), "{error}");
    assert!(!error.contains("invalid_grant"), "{error}");
    assert_eq!(endpoint.exchanges().len(), 1);
}

#[test]
fn an_incomplete_federation_or_a_relative_token_file_builds_no_identity() {
    let egress = TokenEgress::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        UrlPolicy::public_only(),
        Egress::Direct,
    );
    let identities = CloudIdentities::new();
    assert!(
        identities
            .workload_identity(
                &egress,
                anthropic_target(" "),
                &identity_file("incomplete.jwt")
            )
            .is_err()
    );
    assert!(
        identities
            .workload_identity(
                &egress,
                anthropic_target("svac_1"),
                std::path::Path::new("relative/identity.jwt"),
            )
            .is_err()
    );
}

// ---- Which deployment a workload identity credential is served to (`federation_for`) ----

const TOKEN_FILE: &str = "/var/run/secrets/tokens/identity.jwt";

fn anthropic_payload() -> WorkloadIdentityPayload {
    WorkloadIdentityPayload {
        provider: WorkloadProvider::Anthropic,
        audience: "https://api.anthropic.com".to_owned(),
        token_file: TOKEN_FILE.to_owned(),
        federation_rule_id: Some("fdrl_1".to_owned()),
        organization_id: Some("org-uuid-1".to_owned()),
        workspace_id: Some("wrkspc_1".to_owned()),
        identity_provider_id: None,
        service_account_id: Some("svac_1".to_owned()),
    }
}

fn openai_payload() -> WorkloadIdentityPayload {
    WorkloadIdentityPayload {
        provider: WorkloadProvider::Openai,
        audience: "https://auth.openai.com".to_owned(),
        token_file: TOKEN_FILE.to_owned(),
        federation_rule_id: None,
        organization_id: None,
        workspace_id: None,
        identity_provider_id: Some("idp_1".to_owned()),
        service_account_id: Some("sa_1".to_owned()),
    }
}

#[test]
fn a_gateway_wide_credential_is_served_to_a_deployment_of_the_provider_it_federates_with() {
    let (target, file) = federation_for(anthropic_payload(), false, ANTHROPIC_ID).unwrap();
    assert_eq!(
        target,
        FederationTarget::Anthropic {
            federation_rule_id: "fdrl_1".to_owned(),
            organization_id: "org-uuid-1".to_owned(),
            service_account_id: "svac_1".to_owned(),
            workspace_id: Some("wrkspc_1".to_owned()),
        }
    );
    assert_eq!(file, std::path::PathBuf::from(TOKEN_FILE));

    let (target, file) = federation_for(openai_payload(), false, OPENAI_ID).unwrap();
    assert_eq!(
        target,
        FederationTarget::Openai {
            identity_provider_id: "idp_1".to_owned(),
            service_account_id: "sa_1".to_owned(),
        }
    );
    assert_eq!(file, std::path::PathBuf::from(TOKEN_FILE));
}

#[test]
fn the_federation_provider_ids_are_the_adapters_own() {
    assert_eq!(anthropic_target("svac_1").provider(), ANTHROPIC_ID);
    let openai = FederationTarget::Openai {
        identity_provider_id: "idp_1".to_owned(),
        service_account_id: "sa_1".to_owned(),
    };
    assert_eq!(openai.provider(), OPENAI_ID);
}

#[test]
fn an_organization_owned_credential_or_deployment_is_refused_the_host_identity() {
    for (payload, provider) in [
        (anthropic_payload(), ANTHROPIC_ID),
        (openai_payload(), OPENAI_ID),
    ] {
        assert_eq!(
            federation_for(payload, true, provider),
            Err(FederationRefusal::OrganizationOwned)
        );
    }
    assert_eq!(
        FederationRefusal::OrganizationOwned.reason(),
        "an organization's deployment cannot use the gateway host's workload identity"
    );
}

#[test]
fn a_deployment_of_another_provider_is_refused_the_federation() {
    for (payload, provider) in [
        (anthropic_payload(), OPENAI_ID),
        (openai_payload(), ANTHROPIC_ID),
        (anthropic_payload(), "azure"),
        (openai_payload(), "azure"),
        (anthropic_payload(), "bedrock"),
        (openai_payload(), ""),
    ] {
        assert_eq!(
            federation_for(payload, false, provider),
            Err(FederationRefusal::OtherProvider),
            "{provider}"
        );
    }
}

#[test]
fn a_federation_missing_a_required_id_is_refused_as_incomplete() {
    type Clear = fn(&mut WorkloadIdentityPayload);
    let anthropic_ids: [Clear; 3] = [
        |p| p.federation_rule_id = None,
        |p| p.organization_id = None,
        |p| p.service_account_id = None,
    ];
    let openai_ids: [Clear; 2] = [
        |p| p.identity_provider_id = None,
        |p| p.service_account_id = None,
    ];
    let mut cases = Vec::new();
    for clear in anthropic_ids {
        let mut payload = anthropic_payload();
        clear(&mut payload);
        cases.push((payload, ANTHROPIC_ID));
    }
    for clear in openai_ids {
        let mut payload = openai_payload();
        clear(&mut payload);
        cases.push((payload, OPENAI_ID));
    }
    for (payload, provider) in cases {
        assert_eq!(
            federation_for(payload, false, provider),
            Err(FederationRefusal::Incomplete)
        );
    }
}

#[test]
fn an_organization_owned_refusal_comes_before_any_other_reason() {
    let mut payload = anthropic_payload();
    payload.service_account_id = None;
    assert_eq!(
        federation_for(payload, true, OPENAI_ID),
        Err(FederationRefusal::OrganizationOwned)
    );
}
