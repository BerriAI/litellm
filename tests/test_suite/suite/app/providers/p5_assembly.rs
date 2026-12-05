//! How a call's credentials are chosen and how adapters register (plan P5 Task 8, design §7.2,
//! §8.13). The providers here are the test's own: they record what the resolver asks of them.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_util::future::BoxFuture;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::providers::{CallerTokens, CredentialStore, ProviderCredentials, TokenSources};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::credential::{ApiKeyPayload, AwsPayload, CredentialKind, CredentialPayload};
use litellm_domain::ids::{CredentialId, DeploymentId, ModelGroupId, OrgId, UserId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::secret_ref::SecretField;
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::provider::{
    CallerCredential, Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, Provider,
    ProviderId, ProviderPorts, ProviderRegistry, ResolvedCredentials, TokenSource,
    TokenSourceError,
};
use litellm_ports::secrets::{KekId, SealedRecord};
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

const STORED_KEY: &str = "stored-secret-value";
const CLIENT_KEY: &str = "client-secret-value";

struct Fake {
    id: &'static str,
    host: bool,
    host_polled: Arc<AtomicUsize>,
}

impl Provider for Fake {
    fn id(&self) -> ProviderId {
        ProviderId(self.id.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        litellm_test_suite::stubs::no_capabilities()
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: http::HeaderName::from_static("x-fake"),
            value: SecretValue::new(format!("{}:{}", self.id, key.expose())),
        })
    }

    fn host_credentials<'a>(
        &'a self,
        _: &'a DeploymentRow,
    ) -> Option<BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>> {
        self.host.then(|| {
            Box::pin(async move {
                self.host_polled.fetch_add(1, Ordering::SeqCst);
                Ok(ResolvedCredentials::GcpToken(SecretValue::new(
                    "host-token",
                )))
            }) as BoxFuture<'a, _>
        })
    }
}

impl CostBoundProvider for Fake {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        _: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Err(Unboundable {
            unit: "requests",
            reason: "missing_input",
        })
    }
}

fn ports(fake: Fake) -> ProviderPorts {
    ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: Default::default(),
        bound: Arc::new(fake),
    }
}

struct Store {
    rows: Vec<CredentialRow>,
    payload: fn() -> CredentialPayload,
}

impl CredentialStore for Store {
    fn row(&self, d: &DeploymentRow, id: CredentialId) -> Option<CredentialRow> {
        self.rows
            .iter()
            .find(|row| row.id == id && row.owner_org == d.owner_org)
            .cloned()
    }

    fn open<'a>(
        &'a self,
        _: &'a CredentialRow,
    ) -> BoxFuture<'a, Result<CredentialPayload, AppError>> {
        Box::pin(async move { Ok((self.payload)()) })
    }

    fn secret<'a>(
        &'a self,
        _: &'a CredentialRow,
        field: SecretField,
    ) -> BoxFuture<'a, Result<SecretValue, AppError>> {
        Box::pin(async move {
            match field {
                SecretField::Inline(value) => Ok(value),
                SecretField::Reference(_) => Err(AppError::Internal("no references here")),
            }
        })
    }
}

fn api_key() -> CredentialPayload {
    CredentialPayload::ApiKey(ApiKeyPayload {
        api_key: SecretField::Inline(SecretValue::new(STORED_KEY)),
    })
}

fn aws() -> CredentialPayload {
    CredentialPayload::Aws(AwsPayload {
        access_key_id: Some(STORED_KEY.to_owned()),
        secret_access_key: None,
        session_token: None,
        role_arn: None,
        external_id: None,
    })
}

fn credential(owner_org: Option<OrgId>, kind: CredentialKind) -> CredentialRow {
    CredentialRow {
        id: CredentialId::new(Ulid::new()),
        owner_org,
        owner_user_id: None,
        name: "cred".to_owned(),
        kind,
        allowed_provider: None,
        allowed_origins: Vec::new(),
        sealed: SealedRecord {
            kek_id: KekId("kek-1".to_owned()),
            wrapped_dek: b"wrapped".to_vec(),
            ciphertext: b"cipher".to_vec(),
        },
        version: 1,
    }
}

fn deployment(
    provider: &str,
    owner_org: Option<OrgId>,
    cred: Option<&CredentialRow>,
) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org,
        provider: provider.to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse("https://upstream.example/v1").unwrap(),
        },
        upstream_model: "m".to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential_id: cred.map(|row| row.id),
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

struct Setup {
    creds: ProviderCredentials,
    host_polled: Arc<AtomicUsize>,
}

fn setup(
    host: bool,
    rows: Vec<CredentialRow>,
    payload: fn() -> CredentialPayload,
    sources: TokenSources,
) -> Setup {
    let host_polled = Arc::new(AtomicUsize::new(0));
    let registry = ProviderRegistry::new([ports(Fake {
        id: "fake",
        host,
        host_polled: Arc::clone(&host_polled),
    })])
    .unwrap();
    Setup {
        creds: ProviderCredentials::new(
            Arc::new(registry),
            Arc::new(Store { rows, payload }),
            sources,
        ),
        host_polled,
    }
}

fn header_value(credentials: &ResolvedCredentials) -> String {
    match credentials {
        ResolvedCredentials::Header { value, .. } => value.expose().to_owned(),
        _ => panic!("a header credential"),
    }
}

#[tokio::test]
async fn api_key_credentials_resolve_through_provider_credentials_for() {
    let row = credential(None, CredentialKind::ApiKey);
    let s = setup(false, vec![row.clone()], api_key, TokenSources::new());
    let stored = deployment("fake", None, Some(&row));
    let resolved = s.creds.resolve(&stored, None).await.unwrap();
    assert_eq!(header_value(&resolved), format!("fake:{STORED_KEY}"));
    let client_key = SecretValue::new(CLIENT_KEY);
    let resolved = s.creds.resolve(&stored, Some(&client_key)).await.unwrap();
    assert_eq!(header_value(&resolved), format!("fake:{CLIENT_KEY}"));
    let bare = deployment("fake", None, None);
    assert!(matches!(
        s.creds.resolve(&bare, None).await.unwrap(),
        ResolvedCredentials::None
    ));
}

#[tokio::test]
async fn unconfigured_credential_kind_is_refused_without_leaking_the_payload() {
    let row = credential(None, CredentialKind::Aws);
    let s = setup(false, vec![row.clone()], aws, TokenSources::new());
    let d = deployment("fake", None, Some(&row));
    let error = s.creds.resolve(&d, None).await.err().unwrap();
    assert!(matches!(
        error,
        AppError::Internal("the credential kind is not served by this provider")
    ));
    assert!(!format!("{error:?} {error}").contains(STORED_KEY));
}

#[tokio::test]
async fn an_unregistered_provider_is_refused() {
    let s = setup(false, Vec::new(), api_key, TokenSources::new());
    let d = deployment("nobody", None, None);
    assert!(matches!(
        s.creds.resolve(&d, None).await.err().unwrap(),
        AppError::Internal("no adapter serves the provider")
    ));
}

#[tokio::test]
async fn host_identity_is_used_only_by_a_gateway_wide_deployment_without_a_credential() {
    let row = credential(None, CredentialKind::ApiKey);
    let s = setup(true, vec![row.clone()], api_key, TokenSources::new());

    let bare = deployment("fake", None, None);
    let resolved = s.creds.resolve(&bare, None).await.unwrap();
    assert!(matches!(resolved, ResolvedCredentials::GcpToken(_)));
    assert_eq!(s.host_polled.load(Ordering::SeqCst), 1);

    let client_key = SecretValue::new(CLIENT_KEY);
    let with_key = s.creds.resolve(&bare, Some(&client_key)).await.unwrap();
    assert_eq!(header_value(&with_key), format!("fake:{CLIENT_KEY}"));

    let stored = deployment("fake", None, Some(&row));
    let with_row = s.creds.resolve(&stored, None).await.unwrap();
    assert_eq!(header_value(&with_row), format!("fake:{STORED_KEY}"));
    assert_eq!(
        s.host_polled.load(Ordering::SeqCst),
        1,
        "no other path asks the host"
    );
}

#[tokio::test]
async fn an_organizations_deployment_never_falls_back_to_the_host_identity() {
    let org = OrgId::new(Ulid::new());
    let s = setup(true, Vec::new(), api_key, TokenSources::new());
    let private = deployment("fake", Some(org), None);
    let error = s.creds.resolve(&private, None).await.err().unwrap();
    assert!(matches!(
        error,
        AppError::Internal("an organization's deployment has no credential of its own")
    ));
    assert_eq!(s.host_polled.load(Ordering::SeqCst), 0);

    let client_key = SecretValue::new(CLIENT_KEY);
    let own_key = s.creds.resolve(&private, Some(&client_key)).await.unwrap();
    assert_eq!(header_value(&own_key), format!("fake:{CLIENT_KEY}"));
    assert_eq!(s.host_polled.load(Ordering::SeqCst), 0);

    let without_host = setup(false, Vec::new(), api_key, TokenSources::new());
    assert!(matches!(
        without_host.creds.resolve(&private, None).await.unwrap(),
        ResolvedCredentials::None
    ));
}

struct Source {
    asked: Arc<AtomicUsize>,
    outcome: Result<(), TokenSourceError>,
}

impl TokenSource for Source {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            self.asked.fetch_add(1, Ordering::SeqCst);
            assert_eq!(d.credential_id, Some(row.id));
            self.outcome
                .map(|()| ResolvedCredentials::GcpToken(SecretValue::new("from-source")))
        })
    }
}

#[tokio::test]
async fn a_stored_credential_resolves_through_the_source_of_its_kind() {
    let row = credential(None, CredentialKind::Aws);
    let asked = Arc::new(AtomicUsize::new(0));
    let sources = TokenSources::from([(
        CredentialKind::Aws,
        Arc::new(Source {
            asked: Arc::clone(&asked),
            outcome: Ok(()),
        }) as Arc<dyn TokenSource>,
    )]);
    let s = setup(false, vec![row.clone()], aws, sources);
    let d = deployment("fake", None, Some(&row));
    assert!(matches!(
        s.creds.resolve(&d, None).await.unwrap(),
        ResolvedCredentials::GcpToken(_)
    ));
    assert_eq!(asked.load(Ordering::SeqCst), 1);

    let failing = TokenSources::from([(
        CredentialKind::Aws,
        Arc::new(Source {
            asked: Arc::clone(&asked),
            outcome: Err(TokenSourceError("an aws identity cannot be configured")),
        }) as Arc<dyn TokenSource>,
    )]);
    let s = setup(false, vec![row.clone()], aws, failing);
    let error = s.creds.resolve(&d, None).await.err().unwrap();
    assert!(matches!(
        error,
        AppError::Internal("an aws identity cannot be configured")
    ));
    assert!(!format!("{error:?}").contains(STORED_KEY));
}

#[test]
fn a_second_adapter_registers_without_touching_the_resolver() {
    let polled = Arc::new(AtomicUsize::new(0));
    let entry = |id| {
        ports(Fake {
            id,
            host: false,
            host_polled: Arc::clone(&polled),
        })
    };
    let registry = ProviderRegistry::new([entry("fake_a"), entry("fake_b")]).unwrap();
    let ids: Vec<&str> = registry.ids().map(|id| id.0.as_str()).collect();
    assert_eq!(ids, ["fake_a", "fake_b"]);
    let creds = ProviderCredentials::new(
        Arc::new(registry),
        Arc::new(Store {
            rows: Vec::new(),
            payload: api_key,
        }),
        BTreeMap::new(),
    );
    assert_eq!(creds.provider_count(), 2);
    assert!(creds.serves("fake_b"));
    assert!(!creds.serves("fake_c"));
}

#[test]
fn registry_rejects_a_duplicate_provider_id() {
    let polled = Arc::new(AtomicUsize::new(0));
    let entry = || {
        ports(Fake {
            id: "same",
            host: false,
            host_polled: Arc::clone(&polled),
        })
    };
    assert!(ProviderRegistry::new([entry(), entry()]).is_err());
}

#[tokio::test]
async fn a_request_key_is_the_only_credential_a_call_to_a_request_url_gets() {
    let org = OrgId::new(Ulid::new());
    let row = credential(None, CredentialKind::Aws);
    let asked = Arc::new(AtomicUsize::new(0));
    let sources = TokenSources::from([(
        CredentialKind::Aws,
        Arc::new(Source {
            asked: Arc::clone(&asked),
            outcome: Ok(()),
        }) as Arc<dyn TokenSource>,
    )]);
    let s = setup(true, vec![row.clone()], aws, sources);
    let client_key = SecretValue::new(CLIENT_KEY);
    let stored = deployment("fake", None, Some(&row));
    let bare = deployment("fake", None, None);
    let private = deployment("fake", Some(org), None);
    for d in [&stored, &bare, &private] {
        let resolved = s.creds.resolve(d, Some(&client_key)).await.unwrap();
        assert_eq!(header_value(&resolved), format!("fake:{CLIENT_KEY}"));
    }
    assert_eq!(asked.load(Ordering::SeqCst), 0);
    assert_eq!(s.host_polled.load(Ordering::SeqCst), 0);
}

/// An adapter whose calls carry the caller's own token (design §7.3.5, user ruling 28 of
/// 2026-12-04), formatting it the way the compat specs do.
struct CallerFake {
    kind: CallerCredential,
    host_polled: Arc<AtomicUsize>,
}

impl Provider for CallerFake {
    fn id(&self) -> ProviderId {
        ProviderId("caller_fake".to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        litellm_test_suite::stubs::no_capabilities()
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: http::header::AUTHORIZATION,
            value: SecretValue::new(format!("Bearer {}", key.expose())),
        })
    }

    fn caller_credential(&self) -> CallerCredential {
        self.kind
    }

    fn host_credentials<'a>(
        &'a self,
        _: &'a DeploymentRow,
    ) -> Option<BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>> {
        Some(Box::pin(async move {
            self.host_polled.fetch_add(1, Ordering::SeqCst);
            Ok(ResolvedCredentials::GcpToken(SecretValue::new(
                "host-token",
            )))
        }))
    }
}

impl CostBoundProvider for CallerFake {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        _: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Err(Unboundable {
            unit: "requests",
            reason: "missing_input",
        })
    }
}

/// The caller tokens of the test: each user's own token is `token-of-<user>`; what was asked is
/// recorded.
#[derive(Default)]
struct OwnTokens {
    asked: std::sync::Mutex<Vec<(CallerCredential, UserId, Option<CredentialId>)>>,
}

impl CallerTokens for OwnTokens {
    fn token<'a>(
        &'a self,
        kind: CallerCredential,
        user: UserId,
        _d: &'a DeploymentRow,
        row: Option<&'a CredentialRow>,
    ) -> BoxFuture<'a, Result<SecretValue, AppError>> {
        Box::pin(async move {
            self.asked
                .lock()
                .unwrap()
                .push((kind, user, row.map(|row| row.id)));
            Ok(SecretValue::new(format!("token-of-{user}")))
        })
    }
}

struct CallerSetup {
    creds: ProviderCredentials,
    tokens: Arc<OwnTokens>,
    host_polled: Arc<AtomicUsize>,
}

fn caller_setup(kind: CallerCredential, rows: Vec<CredentialRow>, callers: bool) -> CallerSetup {
    let host_polled = Arc::new(AtomicUsize::new(0));
    let registry = ProviderRegistry::new([ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: Default::default(),
        bound: Arc::new(CallerFake {
            kind,
            host_polled: Arc::clone(&host_polled),
        }),
    }])
    .unwrap();
    let tokens = Arc::new(OwnTokens::default());
    let creds = ProviderCredentials::new(
        Arc::new(registry),
        Arc::new(Store {
            rows,
            payload: api_key,
        }),
        TokenSources::new(),
    );
    let creds = if callers {
        creds.with_callers(Arc::clone(&tokens) as Arc<dyn CallerTokens>)
    } else {
        creds
    };
    CallerSetup {
        creds,
        tokens,
        host_polled,
    }
}

fn personal_row(owner_org: Option<OrgId>) -> CredentialRow {
    CredentialRow {
        allowed_provider: Some("caller_fake".to_owned()),
        ..credential(owner_org, CredentialKind::OauthDevice)
    }
}

#[tokio::test]
async fn a_personal_connection_call_carries_only_the_principals_own_token() {
    let org = OrgId::new(Ulid::new());
    let row = personal_row(Some(org));
    let s = caller_setup(
        CallerCredential::PersonalConnection,
        vec![row.clone()],
        true,
    );
    let d = deployment("caller_fake", Some(org), Some(&row));
    let me = UserId::new(Ulid::new());
    let resolved = s.creds.resolve_for(&d, None, Some(me)).await.unwrap();
    assert_eq!(header_value(&resolved), format!("Bearer token-of-{me}"));
    assert_eq!(
        *s.tokens.asked.lock().unwrap(),
        [(CallerCredential::PersonalConnection, me, Some(row.id))]
    );
    assert_eq!(s.host_polled.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_caller_credential_call_without_a_user_principal_is_refused_and_asks_no_one() {
    let row = personal_row(None);
    let s = caller_setup(
        CallerCredential::PersonalConnection,
        vec![row.clone()],
        true,
    );
    let d = deployment("caller_fake", None, Some(&row));
    let refused = s.creds.resolve_for(&d, None, None).await.unwrap_err();
    assert!(matches!(refused, AppError::InvalidRequest { .. }));
    let refused = s.creds.resolve(&d, None).await.unwrap_err();
    assert!(matches!(refused, AppError::InvalidRequest { .. }));
    assert!(s.tokens.asked.lock().unwrap().is_empty());
    assert_eq!(
        s.host_polled.load(Ordering::SeqCst),
        0,
        "the host identity is never a fallback"
    );
}

#[tokio::test]
async fn a_client_key_never_replaces_the_callers_own_token() {
    let row = personal_row(None);
    let s = caller_setup(
        CallerCredential::PersonalConnection,
        vec![row.clone()],
        true,
    );
    let d = deployment("caller_fake", None, Some(&row));
    let client = SecretValue::new(CLIENT_KEY);
    let refused = s
        .creds
        .resolve_for(&d, Some(&client), Some(UserId::new(Ulid::new())))
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::InvalidRequest { .. }));
    assert!(!format!("{refused:?}").contains(CLIENT_KEY));
    assert!(s.tokens.asked.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_personal_connection_call_needs_a_personal_credential_of_the_same_provider() {
    let me = Some(UserId::new(Ulid::new()));
    let api_key_row = CredentialRow {
        allowed_provider: Some("caller_fake".to_owned()),
        ..credential(None, CredentialKind::ApiKey)
    };
    let other_provider = CredentialRow {
        allowed_provider: Some("another".to_owned()),
        ..credential(None, CredentialKind::OauthDevice)
    };
    let owned = CredentialRow {
        owner_user_id: Some(UserId::new(Ulid::new())),
        ..personal_row(None)
    };
    for row in [api_key_row, other_provider, owned] {
        let s = caller_setup(
            CallerCredential::PersonalConnection,
            vec![row.clone()],
            true,
        );
        let d = deployment("caller_fake", None, Some(&row));
        let refused = s.creds.resolve_for(&d, None, me).await.unwrap_err();
        assert!(matches!(refused, AppError::Internal(_)), "{refused:?}");
        assert!(s.tokens.asked.lock().unwrap().is_empty());
    }
    let s = caller_setup(CallerCredential::PersonalConnection, Vec::new(), true);
    let no_credential = deployment("caller_fake", None, None);
    assert!(s.creds.resolve_for(&no_credential, None, me).await.is_err());
    assert_eq!(
        s.host_polled.load(Ordering::SeqCst),
        0,
        "a gateway-wide deployment without a credential does not borrow the host identity"
    );
}

#[tokio::test]
async fn an_org_deployment_never_reaches_another_owners_personal_credential() {
    let org = OrgId::new(Ulid::new());
    let gateway_wide = personal_row(None);
    let s = caller_setup(
        CallerCredential::PersonalConnection,
        vec![gateway_wide.clone()],
        true,
    );
    let d = deployment("caller_fake", Some(org), Some(&gateway_wide));
    let refused = s
        .creds
        .resolve_for(&d, None, Some(UserId::new(Ulid::new())))
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::Internal(_)));
    assert!(s.tokens.asked.lock().unwrap().is_empty());
}

#[tokio::test]
async fn caller_credential_calls_fail_closed_without_a_caller_token_source() {
    let row = personal_row(None);
    let s = caller_setup(
        CallerCredential::PersonalConnection,
        vec![row.clone()],
        false,
    );
    let d = deployment("caller_fake", None, Some(&row));
    let refused = s
        .creds
        .resolve_for(&d, None, Some(UserId::new(Ulid::new())))
        .await
        .unwrap_err();
    assert!(matches!(refused, AppError::Internal(_)));
    let s = caller_setup(CallerCredential::DelegatedOauth, Vec::new(), false);
    let d = deployment("caller_fake", None, None);
    assert!(
        s.creds
            .resolve_for(&d, None, Some(UserId::new(Ulid::new())))
            .await
            .is_err()
    );
    assert_eq!(s.host_polled.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_delegated_oauth_call_asks_for_the_principals_own_token_without_a_credential_row() {
    let s = caller_setup(CallerCredential::DelegatedOauth, Vec::new(), true);
    let d = deployment("caller_fake", None, None);
    let me = UserId::new(Ulid::new());
    let resolved = s.creds.resolve_for(&d, None, Some(me)).await.unwrap();
    assert_eq!(header_value(&resolved), format!("Bearer token-of-{me}"));
    assert_eq!(
        *s.tokens.asked.lock().unwrap(),
        [(CallerCredential::DelegatedOauth, me, None)]
    );
}
