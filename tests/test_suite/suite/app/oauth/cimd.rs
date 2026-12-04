//! Client id metadata documents (design §8.10.12): which ids are fetched at all, how, under which
//! redirect URI rules, with which size cap, and for how long the result is trusted.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use litellm_app::oauth::OAuthErrorKind;
use litellm_app::oauth::registration::{RegistrationService, cimd_client_id};
use litellm_domain::ids::OAuthClientId;
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope, FetchedDocument};
use litellm_ports::oauth::OAuthClientRepo;
use url::Url;

use super::support::{Ids, MemClients, MemFlows, REDIRECT, Registration, TestClock, rig};

const DOCUMENT_URL: &str = "https://client.example.org/metadata.json";
const CAP: u64 = 64 * 1024;

#[derive(Clone)]
struct Call {
    anonymous: bool,
    url: String,
    max_bytes: u64,
}

/// A vendor-boundary fake that answers with a scripted body or error and honours the byte limit
/// the way the port contract says a fetcher does.
#[derive(Clone)]
struct ScriptedFetcher {
    answer: Arc<Mutex<Result<Vec<u8>, FetchError>>>,
    calls: Arc<Mutex<Vec<Call>>>,
}

impl ScriptedFetcher {
    fn new() -> ScriptedFetcher {
        ScriptedFetcher {
            answer: Arc::new(Mutex::new(Err(FetchError::Failed))),
            calls: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn answer_with(&self, answer: Result<Vec<u8>, FetchError>) {
        *self.answer.lock().unwrap() = answer;
    }

    fn document(&self, redirect_uris: &[&str]) {
        self.answer_with(Ok(document_json(DOCUMENT_URL, redirect_uris).into_bytes()));
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }
}

impl DocumentFetcher for ScriptedFetcher {
    fn fetch<'a>(
        &'a self,
        scope: FetchScope,
        url: &'a Url,
        max_bytes: u64,
    ) -> futures_util::future::BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        self.calls.lock().unwrap().push(Call {
            anonymous: matches!(scope, FetchScope::Anonymous),
            url: url.to_string(),
            max_bytes,
        });
        let answer = self.answer.lock().unwrap().clone();
        Box::pin(async move {
            let data = answer?;
            if u64::try_from(data.len()).unwrap_or(u64::MAX) > max_bytes {
                return Err(FetchError::TooLarge);
            }
            Ok(FetchedDocument {
                content_type: Some("application/json".to_owned()),
                data: Bytes::from(data),
            })
        })
    }
}

fn document_json(client_id: &str, redirect_uris: &[&str]) -> String {
    serde_json::json!({
        "client_id": client_id,
        "client_name": "Document Client",
        "redirect_uris": redirect_uris,
    })
    .to_string()
}

struct CimdRig {
    clock: TestClock,
    fetcher: ScriptedFetcher,
    clients: MemClients,
    service: Registration,
    ttl: Duration,
    id: OAuthClientId,
}

fn cimd_rig() -> CimdRig {
    let base = rig();
    let clock = TestClock::new();
    let fetcher = ScriptedFetcher::new();
    let clients = MemClients::default();
    let service = RegistrationService::new(
        clients.clone(),
        MemFlows::with_clock(clock.clone()),
        Arc::new(fetcher.clone()),
        Arc::new(Ids),
        Arc::clone(&base.cfg),
    );
    CimdRig {
        clock,
        fetcher,
        clients,
        service,
        ttl: base.cfg.cimd_ttl,
        id: cimd_client_id(&Url::parse(DOCUMENT_URL).unwrap()),
    }
}

impl CimdRig {
    async fn stored(&self) -> bool {
        self.clients.get(self.id).await.unwrap().is_some()
    }
}

#[tokio::test]
async fn ids_that_are_not_fetchable_https_documents_are_unknown_clients_and_never_fetched() {
    let rig = cimd_rig();
    rig.fetcher.document(&[REDIRECT]);
    for id in [
        "http://client.example.org/metadata.json",
        "https://client.example.org",
        "https://client.example.org/",
        "https://user@client.example.org/metadata.json",
        "https://user:pw@client.example.org/metadata.json",
        "https://client.example.org/metadata.json#fragment",
        "https://",
        "ftp://client.example.org/metadata.json",
    ] {
        let error = rig.service.resolve_client(id).await.unwrap_err();
        assert_eq!(error.kind, OAuthErrorKind::InvalidClient, "`{id}`");
    }
    assert!(
        rig.fetcher.calls().is_empty(),
        "no refused id reaches the fetcher"
    );
}

#[tokio::test]
async fn a_document_is_fetched_anonymously_with_the_64_kib_cap_and_names_the_client() {
    let rig = cimd_rig();
    rig.fetcher.document(&[REDIRECT]);
    let record = rig.service.resolve_client(DOCUMENT_URL).await.unwrap();
    let calls = rig.fetcher.calls();
    assert_eq!(calls.len(), 1);
    assert!(
        calls[0].anonymous,
        "an anonymous scope is public-only, whatever the platform allows"
    );
    assert_eq!(calls[0].url, DOCUMENT_URL);
    assert_eq!(calls[0].max_bytes, CAP);
    assert_eq!(record.wire_id, DOCUMENT_URL);
    assert_eq!(record.id, rig.id);
    assert_eq!(record.redirect_uris, vec![REDIRECT.to_owned()]);
    assert_eq!(record.name.as_deref(), Some("Document Client"));
    assert!(
        rig.stored().await,
        "the document client is stored under its derived id"
    );
}

#[tokio::test]
async fn a_document_over_the_cap_or_a_refused_fetch_is_an_invalid_client_and_stores_nothing() {
    let rig = cimd_rig();
    let padding = "x".repeat(usize::try_from(CAP).unwrap());
    let oversized = format!(
        r#"{{"client_id":"{DOCUMENT_URL}","redirect_uris":["{REDIRECT}"],"client_name":"{padding}"}}"#
    );
    let answers = [
        Ok(oversized.into_bytes()),
        Err(FetchError::TooLarge),
        Err(FetchError::Refused),
        Err(FetchError::Failed),
    ];
    for answer in answers {
        rig.fetcher.answer_with(answer);
        let error = rig.service.resolve_client(DOCUMENT_URL).await.unwrap_err();
        assert_eq!(error.kind, OAuthErrorKind::InvalidClient);
        assert!(!rig.stored().await);
    }
    assert_eq!(rig.fetcher.calls().len(), 4, "a refusal is not cached");
}

#[tokio::test]
async fn a_document_that_does_not_describe_a_public_client_of_its_own_id_is_refused() {
    let rig = cimd_rig();
    for body in [
        document_json("https://other.example.org/metadata.json", &[REDIRECT]),
        serde_json::json!({
            "client_id": DOCUMENT_URL,
            "redirect_uris": [REDIRECT],
            "token_endpoint_auth_method": "client_secret_basic",
        })
        .to_string(),
        "not json".to_owned(),
        "[]".to_owned(),
        String::new(),
    ] {
        rig.fetcher.answer_with(Ok(body.clone().into_bytes()));
        let error = rig.service.resolve_client(DOCUMENT_URL).await.unwrap_err();
        assert_eq!(error.kind, OAuthErrorKind::InvalidClient, "{body}");
        assert!(!rig.stored().await, "{body}");
    }
    rig.fetcher.answer_with(Ok(serde_json::json!({
        "client_id": DOCUMENT_URL,
        "redirect_uris": [REDIRECT],
        "token_endpoint_auth_method": "none",
    })
    .to_string()
    .into_bytes()));
    assert!(rig.service.resolve_client(DOCUMENT_URL).await.is_ok());
}

#[tokio::test]
async fn a_documents_redirect_uris_follow_the_registration_rules() {
    let rig = cimd_rig();
    let refused: Vec<Vec<&str>> = vec![
        vec![],
        vec![
            "http://127.0.0.1:1/a",
            "http://127.0.0.1:2/a",
            "http://127.0.0.1:3/a",
            "http://127.0.0.1:4/a",
            "http://127.0.0.1:5/a",
        ],
        vec!["https://evil.example.test/cb"],
        vec!["http://127.0.0.1:1/a#frag"],
        vec!["http://user@127.0.0.1:1/a"],
        vec!["http://127.0.0.1:1/a", "http://127.0.0.1:1/a"],
        vec!["javascript:alert(1)"],
    ];
    for uris in refused {
        rig.fetcher.document(&uris);
        let error = rig.service.resolve_client(DOCUMENT_URL).await.unwrap_err();
        assert_eq!(error.kind, OAuthErrorKind::InvalidClient, "{uris:?}");
        assert!(!rig.stored().await, "{uris:?}");
    }
    rig.fetcher.document(&[
        "https://app.trusted.example.test/cb",
        "http://127.0.0.1:9/a",
    ]);
    let record = rig.service.resolve_client(DOCUMENT_URL).await.unwrap();
    assert_eq!(
        record.redirect_uris,
        vec![
            "https://app.trusted.example.test/cb".to_owned(),
            "http://127.0.0.1:9/a".to_owned()
        ]
    );
}

#[tokio::test]
async fn a_validated_document_is_trusted_for_24_hours_and_refetched_after() {
    let rig = cimd_rig();
    assert_eq!(rig.ttl, Duration::from_secs(24 * 3_600));
    rig.fetcher.document(&[REDIRECT]);
    rig.service.resolve_client(DOCUMENT_URL).await.unwrap();

    // The document changes at its origin; inside the day the cached answer still serves.
    rig.fetcher.document(&["http://127.0.0.1:9/changed"]);
    rig.clock.advance(rig.ttl - Duration::from_secs(1));
    let cached = rig.service.resolve_client(DOCUMENT_URL).await.unwrap();
    assert_eq!(cached.redirect_uris, vec![REDIRECT.to_owned()]);
    assert_eq!(
        rig.fetcher.calls().len(),
        1,
        "one second before expiry: cached"
    );

    rig.clock.advance(Duration::from_secs(1));
    let fresh = rig.service.resolve_client(DOCUMENT_URL).await.unwrap();
    assert_eq!(
        fresh.redirect_uris,
        vec!["http://127.0.0.1:9/changed".to_owned()]
    );
    assert_eq!(
        rig.fetcher.calls().len(),
        2,
        "at expiry the document is fetched again"
    );
}

#[tokio::test]
async fn after_expiry_a_document_that_became_unreachable_is_refused_not_served_from_the_cache() {
    let rig = cimd_rig();
    rig.fetcher.document(&[REDIRECT]);
    rig.service.resolve_client(DOCUMENT_URL).await.unwrap();
    rig.clock.advance(rig.ttl);
    rig.fetcher.answer_with(Err(FetchError::Failed));
    let error = rig.service.resolve_client(DOCUMENT_URL).await.unwrap_err();
    assert_eq!(error.kind, OAuthErrorKind::InvalidClient);
}
