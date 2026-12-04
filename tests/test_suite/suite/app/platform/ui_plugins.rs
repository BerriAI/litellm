//! UI plugins (design §8.23.21): who may manage and proxy, what the proxy sends and returns, and
//! how identity claims are sealed, bound to a plugin and expired. The registry, the key store, the
//! egress and the key ring are in-memory stand-ins for the ports; the use cases are the real ones.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::platform::ui_plugins::{
    PluginError, ProxyRequest, UiPluginDraft, UiPluginPatch, UiPluginSettings, UiPlugins,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{CredentialId, OrgId, UiPluginId, UserId};
use litellm_ports::clock::Clock;
use litellm_ports::tenancy::{Actor, AuditEntry};
use litellm_ports::ui_plugins::{
    UiPluginRepo, UiPluginRow, UiPluginStoreError, UpstreamFault, UpstreamReply,
};
use litellm_test_suite::spans::LogCapture;
use litellm_test_suite::ui_plugin_fakes::{MemKeys, Ring, ScriptedUpstream};
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

const START: i64 = 1_800_000_000;
const LIFETIME: i64 = 30;
const BODY_CAP: usize = 1024;

#[derive(Clone, Default)]
struct MemRepo {
    rows: Arc<Mutex<Vec<UiPluginRow>>>,
    lookups: Arc<AtomicUsize>,
    audits: Arc<Mutex<Vec<String>>>,
    credential_owners: Arc<Mutex<HashMap<CredentialId, Option<OrgId>>>>,
}

impl UiPluginRepo for MemRepo {
    async fn get(&self, id: UiPluginId) -> Result<UiPluginRow, UiPluginStoreError> {
        self.rows
            .lock()
            .unwrap()
            .iter()
            .find(|row| row.id == id)
            .cloned()
            .ok_or(UiPluginStoreError::NotFound)
    }

    async fn by_name(&self, name: &str) -> Result<Option<UiPluginRow>, UiPluginStoreError> {
        self.lookups.fetch_add(1, Ordering::SeqCst);
        Ok(self
            .rows
            .lock()
            .unwrap()
            .iter()
            .find(|row| row.draft.name == name)
            .cloned())
    }

    async fn list(
        &self,
        after: Option<UiPluginId>,
        limit: u32,
    ) -> Result<Vec<UiPluginRow>, UiPluginStoreError> {
        let mut rows: Vec<UiPluginRow> = self
            .rows
            .lock()
            .unwrap()
            .iter()
            .filter(|row| after.is_none_or(|after| row.id > after))
            .cloned()
            .collect();
        rows.sort_by_key(|row| row.id);
        rows.truncate(limit as usize);
        Ok(rows)
    }

    async fn create(
        &self,
        _audit: &AuditEntry,
        id: UiPluginId,
        draft: &litellm_ports::ui_plugins::UiPluginDraft,
    ) -> Result<UiPluginRow, UiPluginStoreError> {
        let mut rows = self.rows.lock().unwrap();
        if rows.iter().any(|row| row.draft.name == draft.name) {
            return Err(UiPluginStoreError::NameTaken);
        }
        let row = UiPluginRow {
            id,
            version: 1,
            draft: draft.clone(),
        };
        rows.push(row.clone());
        Ok(row)
    }

    async fn update(
        &self,
        _audit: &AuditEntry,
        id: UiPluginId,
        expected_version: u64,
        draft: &litellm_ports::ui_plugins::UiPluginDraft,
    ) -> Result<UiPluginRow, UiPluginStoreError> {
        let mut rows = self.rows.lock().unwrap();
        let row = rows
            .iter_mut()
            .find(|row| row.id == id)
            .ok_or(UiPluginStoreError::NotFound)?;
        if row.version != expected_version {
            return Err(UiPluginStoreError::Conflict);
        }
        row.version += 1;
        row.draft = draft.clone();
        Ok(row.clone())
    }

    async fn delete(
        &self,
        _audit: &AuditEntry,
        id: UiPluginId,
        expected_version: u64,
    ) -> Result<(), UiPluginStoreError> {
        let mut rows = self.rows.lock().unwrap();
        let at = rows
            .iter()
            .position(|row| row.id == id)
            .ok_or(UiPluginStoreError::NotFound)?;
        if rows[at].version != expected_version {
            return Err(UiPluginStoreError::Conflict);
        }
        rows.remove(at);
        Ok(())
    }

    async fn audit_failure(
        &self,
        _audit: &AuditEntry,
        _id: UiPluginId,
        reason: &'static str,
    ) -> Result<(), UiPluginStoreError> {
        self.audits.lock().unwrap().push(reason.to_owned());
        Ok(())
    }

    async fn credential_owner(
        &self,
        id: CredentialId,
    ) -> Result<Option<Option<OrgId>>, UiPluginStoreError> {
        Ok(self.credential_owners.lock().unwrap().get(&id).copied())
    }
}

#[derive(Clone)]
struct TickClock(Arc<AtomicI64>);

impl Clock for TickClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_second(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

type Service = UiPlugins<MemRepo, MemKeys, ScriptedUpstream, Ring, TickClock, UlidGen>;

struct Env {
    service: Service,
    repo: MemRepo,
    keys: MemKeys,
    upstream: ScriptedUpstream,
    now: Arc<AtomicI64>,
}

fn env() -> Env {
    configured(LIFETIME, BODY_CAP, Vec::new())
}

fn configured(lifetime: i64, body_cap: usize, custom_key_headers: Vec<String>) -> Env {
    let repo = MemRepo::default();
    let keys = MemKeys::default();
    let upstream = ScriptedUpstream::default();
    let now = Arc::new(AtomicI64::new(START));
    let service = UiPlugins::new(
        (repo.clone(), keys.clone(), upstream.clone()),
        (Ring, TickClock(Arc::clone(&now)), UlidGen),
        UiPluginSettings {
            console_origin: Some(Url::parse("https://console.example.com").unwrap()),
            target_check: Arc::new(|url| url.host_str() != Some("internal.example.local")),
            custom_key_headers,
            claim_lifetime_seconds: lifetime,
            max_body_bytes: body_cap,
        },
    );
    Env {
        service,
        repo,
        keys,
        upstream,
        now,
    }
}

fn user(n: u128) -> UserId {
    UserId::new(Ulid::from_parts(1_800_000_000_000, n))
}

fn actor(role: Role, scope: RoleScope) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user: user(1) },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: "test".to_owned(),
    }
}

fn admin() -> Actor {
    actor(Role::PlatformAdmin, RoleScope::Platform)
}

fn draft(name: &str, credential: Option<CredentialId>) -> UiPluginDraft {
    UiPluginDraft {
        name: name.to_owned(),
        display_name: None,
        url: Url::parse("https://plugin.example.com/app").unwrap(),
        credential,
        enabled: true,
    }
}

fn credential(env: &Env, key: &str) -> CredentialId {
    let id = CredentialId::new(Ulid::new());
    env.keys.0.lock().unwrap().insert(id, key.to_owned());
    env.repo.credential_owners.lock().unwrap().insert(id, None);
    id
}

fn request(plugin: &str, path: &str) -> ProxyRequest {
    ProxyRequest {
        plugin: plugin.to_owned(),
        path: path.to_owned(),
        query: Some("v=1".to_owned()),
        method: "POST".to_owned(),
        headers: [
            ("cookie", "session=secret-cookie"),
            ("authorization", "Bearer gateway-key"),
            ("x-mcp-servers", "a,b"),
            ("x-litellm-user-role", "forged"),
            ("accept", "text/html"),
        ]
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect(),
        body: Bytes::from_static(b"payload"),
    }
}

fn secret(text: &str) -> SecretValue {
    SecretValue::new(text.to_owned())
}

#[tokio::test]
async fn the_platform_administrator_manages_plugins_and_a_name_is_taken_once() {
    let env = env();
    let created = env
        .service
        .create(&admin(), draft("one", None))
        .await
        .unwrap();
    assert_eq!(
        env.service.create(&admin(), draft("one", None)).await,
        Err(AdminFailure::Conflict)
    );
    let patch = UiPluginPatch {
        enabled: Some(false),
        display_name: Some(Some("One".to_owned())),
        ..UiPluginPatch::default()
    };
    let updated = env
        .service
        .update(&admin(), created.id, created.version, patch.clone())
        .await
        .unwrap();
    assert!(!updated.draft.enabled);
    assert_eq!(updated.draft.display_name.as_deref(), Some("One"));
    assert_eq!(
        env.service
            .update(&admin(), created.id, created.version, patch)
            .await,
        Err(AdminFailure::VersionConflict)
    );
    assert_eq!(env.service.list(&admin(), None, 10).await.unwrap().len(), 1);
    env.service
        .delete(&admin(), created.id, Some(updated.version))
        .await
        .unwrap();
    assert!(
        env.service
            .list(&admin(), None, 10)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn nobody_but_the_platform_administrator_writes_a_plugin() {
    let env = env();
    let created = env
        .service
        .create(&admin(), draft("one", None))
        .await
        .unwrap();
    let org = OrgId::new(Ulid::new());
    for who in [
        actor(Role::PlatformViewer, RoleScope::Platform),
        actor(Role::OrgAdmin, RoleScope::Org(org)),
        actor(Role::Member, RoleScope::Org(org)),
    ] {
        assert_eq!(
            env.service.create(&who, draft("two", None)).await,
            Err(AdminFailure::Forbidden),
            "{:?}",
            who.subject.grants
        );
        assert_eq!(
            env.service
                .update(&who, created.id, created.version, UiPluginPatch::default())
                .await,
            Err(AdminFailure::Forbidden)
        );
        assert_eq!(
            env.service.delete(&who, created.id, None).await,
            Err(AdminFailure::Forbidden)
        );
    }
    assert_eq!(env.service.list(&admin(), None, 10).await.unwrap().len(), 1);
}

#[tokio::test]
async fn a_root_on_the_console_origin_an_unreachable_address_or_a_bad_name_is_refused_at_write() {
    let env = env();
    let mut same_origin = draft("one", None);
    same_origin.url = Url::parse("https://console.example.com/plugins").unwrap();
    let mut internal = draft("two", None);
    internal.url = Url::parse("https://internal.example.local/app").unwrap();
    let bad_name = draft("Not A Name", None);
    for (case, refused) in [(same_origin, "url"), (internal, "url"), (bad_name, "name")] {
        match env.service.create(&admin(), case).await {
            Err(AdminFailure::Validation { fields }) => assert_eq!(fields[0].path, refused),
            other => panic!("expected a validation failure on {refused}, got {other:?}"),
        }
    }
    assert!(
        env.service
            .list(&admin(), None, 10)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn a_credential_that_is_missing_or_an_organizations_is_not_a_plugin_key() {
    let env = env();
    let missing = CredentialId::new(Ulid::new());
    let owned = CredentialId::new(Ulid::new());
    env.repo
        .credential_owners
        .lock()
        .unwrap()
        .insert(owned, Some(OrgId::new(Ulid::new())));
    for id in [missing, owned] {
        match env.service.create(&admin(), draft("one", Some(id))).await {
            Err(AdminFailure::Validation { fields }) => assert_eq!(fields[0].path, "credential_id"),
            other => panic!("expected a validation failure, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn a_caller_who_is_not_the_platform_administrator_is_refused_before_the_plugin_is_looked_up()
{
    let env = env();
    env.service
        .create(&admin(), draft("one", None))
        .await
        .unwrap();
    let org = OrgId::new(Ulid::new());
    for who in [
        actor(Role::PlatformViewer, RoleScope::Platform),
        actor(Role::OrgAdmin, RoleScope::Org(org)),
        actor(Role::Member, RoleScope::Org(org)),
    ] {
        for plugin in ["one", "absent"] {
            let before = env.repo.lookups.load(Ordering::SeqCst);
            assert_eq!(
                env.service.proxy(&who, request(plugin, "x")).await,
                Err(PluginError::Forbidden),
                "{plugin} for {:?}",
                who.subject.grants
            );
            assert_eq!(
                env.repo.lookups.load(Ordering::SeqCst),
                before,
                "a refused caller learns nothing about which plugins exist"
            );
        }
    }
    assert!(env.upstream.sent.lock().unwrap().is_empty());
}

#[tokio::test]
async fn the_proxy_sends_the_plugins_key_and_the_callers_identity_and_none_of_the_callers_credentials()
 {
    let env = env();
    let key = credential(&env, "plugin-key-0001");
    env.service
        .create(&admin(), draft("one", Some(key)))
        .await
        .unwrap();
    env.service
        .proxy(&admin(), request("one", "static/app.js"))
        .await
        .unwrap();
    let sent = env.upstream.sent.lock().unwrap().remove(0);
    assert_eq!(sent.method, "POST");
    assert_eq!(sent.url, "https://plugin.example.com/app/static/app.js?v=1");
    assert_eq!(sent.bearer.as_deref(), Some("plugin-key-0001"));
    assert_eq!(sent.body, Bytes::from_static(b"payload"));
    let names: Vec<&str> = sent.headers.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        ["accept", "x-litellm-user-id", "x-litellm-user-role"]
    );
    let role = sent
        .headers
        .iter()
        .find(|(name, _)| name == "x-litellm-user-role")
        .map(|(_, value)| value.as_str());
    assert_eq!(
        role,
        Some("platform_admin"),
        "the forged role header is replaced"
    );
    assert!(!format!("{sent:?}").contains("secret-cookie"));
}

#[tokio::test]
async fn the_proxy_adds_no_key_without_a_credential_and_no_user_header_without_a_user() {
    let env = env();
    env.service
        .create(&admin(), draft("one", None))
        .await
        .unwrap();
    let master = Actor {
        subject: Subject {
            caller: Caller::MasterKey,
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "master".to_owned(),
    };
    env.service
        .proxy(&master, request("one", ""))
        .await
        .unwrap();
    let sent = env.upstream.sent.lock().unwrap().remove(0);
    assert_eq!(sent.bearer, None);
    assert!(
        sent.headers
            .iter()
            .all(|(name, _)| name != "x-litellm-user-id")
    );
    assert!(
        sent.headers
            .iter()
            .any(|(name, _)| name == "x-litellm-user-role")
    );
    assert_eq!(sent.url, "https://plugin.example.com/app/?v=1");
}

#[tokio::test]
async fn a_path_that_climbs_a_disabled_plugin_and_an_unknown_plugin_reach_nothing() {
    let env = env();
    let mut off = draft("off", None);
    off.enabled = false;
    env.service
        .create(&admin(), draft("one", None))
        .await
        .unwrap();
    env.service.create(&admin(), off).await.unwrap();
    assert_eq!(
        env.service
            .proxy(&admin(), request("one", "../admin"))
            .await,
        Err(PluginError::BadRequest)
    );
    assert_eq!(
        env.service
            .proxy(&admin(), request("one", "a%2f..%2fb"))
            .await,
        Err(PluginError::BadRequest)
    );
    assert_eq!(
        env.service.proxy(&admin(), request("off", "x")).await,
        Err(PluginError::NotFound)
    );
    assert_eq!(
        env.service.proxy(&admin(), request("absent", "x")).await,
        Err(PluginError::NotFound)
    );
    assert!(env.upstream.sent.lock().unwrap().is_empty());
}

#[tokio::test]
async fn the_answer_loses_cookies_and_encodings_and_gains_the_sandbox_policy() {
    let env = env();
    env.service
        .create(&admin(), draft("one", None))
        .await
        .unwrap();
    *env.upstream.next.lock().unwrap() = Some(Ok(UpstreamReply {
        status: 302,
        headers: vec![
            ("location".to_owned(), "/elsewhere".to_owned()),
            ("set-cookie".to_owned(), "a=b".to_owned()),
            ("content-encoding".to_owned(), "gzip".to_owned()),
            (
                "content-security-policy".to_owned(),
                "default-src *".to_owned(),
            ),
        ],
        body: Bytes::from_static(b"moved"),
    }));
    let reply = env
        .service
        .proxy(&admin(), request("one", "x"))
        .await
        .unwrap();
    assert_eq!(reply.status, 302, "a redirect is returned, not followed");
    assert_eq!(
        reply.headers,
        [
            ("location".to_owned(), "/elsewhere".to_owned()),
            ("content-security-policy".to_owned(), "sandbox".to_owned()),
            ("x-content-type-options".to_owned(), "nosniff".to_owned()),
        ]
    );
}

#[tokio::test]
async fn a_plugin_that_does_not_answer_is_a_bad_gateway_audited_without_its_address() {
    let env = env();
    env.service
        .create(&admin(), draft("one", None))
        .await
        .unwrap();
    for (fault, reason) in [
        (UpstreamFault::Failed, "failed"),
        (UpstreamFault::Refused, "refused"),
        (UpstreamFault::TooLarge, "too_large"),
    ] {
        *env.upstream.next.lock().unwrap() = Some(Err(fault));
        let error = env
            .service
            .proxy(&admin(), request("one", "x"))
            .await
            .unwrap_err();
        assert_eq!(error, PluginError::BadGateway);
        assert!(!format!("{error:?} {error}").contains("plugin.example.com"));
        assert_eq!(
            env.repo.audits.lock().unwrap().last().map(String::as_str),
            Some(reason)
        );
    }
    assert_eq!(env.repo.audits.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn a_claim_is_for_one_plugin_and_ends_after_its_lifetime() {
    let env = env();
    let key_a = credential(&env, "key-of-a");
    let key_b = credential(&env, "key-of-b");
    env.service
        .create(&admin(), draft("a", Some(key_a)))
        .await
        .unwrap();
    env.service
        .create(&admin(), draft("b", Some(key_b)))
        .await
        .unwrap();
    let token = env.service.auth_token(&admin(), "a").await.unwrap();

    let claim = env
        .service
        .verify_token("a", &secret("key-of-a"), &token)
        .await
        .unwrap();
    assert_eq!(claim.plugin, "a");
    assert_eq!(claim.user_id, user(1).to_string());
    assert_eq!(claim.user_role, "platform_admin");
    assert_eq!(claim.exp, START + LIFETIME);

    assert_eq!(
        env.service
            .verify_token("b", &secret("key-of-b"), &token)
            .await,
        Err(PluginError::InvalidToken),
        "plugin A's token fails at plugin B"
    );
    env.now.store(START + LIFETIME - 1, Ordering::SeqCst);
    assert!(
        env.service
            .verify_token("a", &secret("key-of-a"), &token)
            .await
            .is_ok()
    );
    env.now.store(START + LIFETIME, Ordering::SeqCst);
    assert_eq!(
        env.service
            .verify_token("a", &secret("key-of-a"), &token)
            .await,
        Err(PluginError::InvalidToken)
    );
}

#[tokio::test]
async fn an_altered_or_truncated_or_foreign_token_is_refused() {
    let env = env();
    let key = credential(&env, "key-of-a");
    env.service
        .create(&admin(), draft("a", Some(key)))
        .await
        .unwrap();
    let token = env.service.auth_token(&admin(), "a").await.unwrap();
    let mut flipped: Vec<char> = token.chars().collect();
    let at = flipped.len() / 2;
    flipped[at] = if flipped[at] == 'A' { 'B' } else { 'A' };
    for bad in [
        flipped.into_iter().collect::<String>(),
        token[..token.len() - 4].to_owned(),
        String::new(),
        "not-a-token".to_owned(),
        "A".repeat(4096),
    ] {
        assert_eq!(
            env.service
                .verify_token("a", &secret("key-of-a"), &bad)
                .await,
            Err(PluginError::InvalidToken),
            "{bad:.20}"
        );
    }
}

#[tokio::test]
async fn verification_needs_the_plugins_own_key() {
    let env = env();
    let key = credential(&env, "key-of-a");
    env.service
        .create(&admin(), draft("a", Some(key)))
        .await
        .unwrap();
    env.service
        .create(&admin(), draft("keyless", None))
        .await
        .unwrap();
    let token = env.service.auth_token(&admin(), "a").await.unwrap();
    let keyless_token = env.service.auth_token(&admin(), "keyless").await.unwrap();
    for (plugin, key, token) in [
        ("a", "wrong-key", &token),
        ("a", "", &token),
        ("keyless", "key-of-a", &keyless_token),
        ("absent", "key-of-a", &token),
    ] {
        assert_eq!(
            env.service.verify_token(plugin, &secret(key), token).await,
            Err(PluginError::Unauthorized),
            "{plugin}"
        );
    }
}

#[tokio::test]
async fn a_disabled_plugin_gets_no_claim_and_is_not_listed_and_the_list_shows_no_key() {
    let env = env();
    let key = credential(&env, "key-of-a");
    let mut off = draft("off", None);
    off.enabled = false;
    env.service
        .create(&admin(), draft("a", Some(key)))
        .await
        .unwrap();
    env.service.create(&admin(), off).await.unwrap();
    assert_eq!(
        env.service.auth_token(&admin(), "off").await,
        Err(PluginError::NotFound)
    );
    let listed = env.service.public_list().await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].name, "a");
    assert_eq!(
        listed[0].display_name, "a",
        "the name stands in for a missing display name"
    );
    assert!(!format!("{listed:?}").contains("key-of-a"));
}

/// A plugin's key leaves the gateway once, as the bearer of the request to that plugin. Every
/// answer of the use cases (admin and public, success and refusal), the error texts, the audit
/// reasons, the `Debug` of a held key and everything logged or traced while they ran are free of it.
#[tokio::test]
async fn plugin_key_never_appears_in_api_responses_logs_or_debug() {
    const KEY: &str = "plugin-key-canary-7c1e4b9a02d5f863";
    let logs = LogCapture::install();
    let env = env();
    let key = credential(&env, KEY);
    let mut seen: Vec<(&str, String)> = Vec::new();

    let created = env
        .service
        .create(&admin(), draft("one", Some(key)))
        .await
        .unwrap();
    seen.push(("the create answer", format!("{created:?}")));
    let patch = UiPluginPatch {
        display_name: Some(Some("One".to_owned())),
        ..UiPluginPatch::default()
    };
    let updated = env
        .service
        .update(&admin(), created.id, created.version, patch)
        .await;
    seen.push(("the update answer", format!("{updated:?}")));
    seen.push((
        "the get answer",
        format!("{:?}", env.service.get(&admin(), created.id).await),
    ));
    seen.push((
        "the admin list",
        format!("{:?}", env.service.list(&admin(), None, 50).await),
    ));
    seen.push((
        "the public list",
        format!("{:?}", env.service.public_list().await),
    ));

    let token = env.service.auth_token(&admin(), "one").await.unwrap();
    seen.push(("the claim token", token.clone()));
    seen.push((
        "a verified claim",
        format!(
            "{:?}",
            env.service.verify_token("one", &secret(KEY), &token).await
        ),
    ));
    seen.push((
        "a refused verification",
        format!(
            "{:?}",
            env.service
                .verify_token("one", &secret("wrong-key"), &token)
                .await
        ),
    ));
    seen.push((
        "a refused token",
        format!(
            "{:?}",
            env.service
                .verify_token("one", &secret(KEY), "not-a-token")
                .await
        ),
    ));

    let reply = env.service.proxy(&admin(), request("one", "x")).await;
    seen.push(("the proxy answer", format!("{reply:?}")));
    for fault in [
        UpstreamFault::Failed,
        UpstreamFault::Refused,
        UpstreamFault::TooLarge,
    ] {
        *env.upstream.next.lock().unwrap() = Some(Err(fault));
        let error = env
            .service
            .proxy(&admin(), request("one", "x"))
            .await
            .unwrap_err();
        seen.push(("a proxy failure", format!("{error:?} {error}")));
    }
    seen.push((
        "the audit reasons",
        format!("{:?}", env.repo.audits.lock().unwrap()),
    ));
    seen.push(("the held key", format!("{:?}", secret(KEY))));
    seen.push(("the logs and spans", logs.text()));

    for (place, text) in &seen {
        assert!(!text.contains(KEY), "the plugin key is in {place}: {text}");
    }
    let sent = env.upstream.sent.lock().unwrap();
    assert!(!sent.is_empty(), "the proxy reached the plugin");
    for request in sent.iter() {
        assert_eq!(request.bearer.as_deref(), Some(KEY));
        let elsewhere = format!(
            "{} {} {:?} {:?}",
            request.method, request.url, request.headers, request.body
        );
        assert!(
            !elsewhere.contains(KEY),
            "the key rides as the bearer only: {elsewhere}"
        );
    }
}

fn write_request(plugin: &str) -> ProxyRequest {
    ProxyRequest {
        method: "POST".to_owned(),
        ..request(plugin, "x")
    }
}

#[tokio::test]
async fn a_write_claim_is_the_callers_own_for_this_plugin_and_still_good() {
    let env = env();
    env.service
        .create(&admin(), draft("a", None))
        .await
        .unwrap();
    env.service
        .create(&admin(), draft("b", None))
        .await
        .unwrap();
    let token = env.service.auth_token(&admin(), "a").await.unwrap();
    assert_eq!(
        env.service.authorize_write(&admin(), "a", &token).await,
        Ok(())
    );

    assert_eq!(
        env.service.authorize_write(&admin(), "b", &token).await,
        Err(PluginError::InvalidToken),
        "a claim for another plugin is refused"
    );
    let other_user = Actor {
        subject: Subject {
            caller: Caller::Session { user: user(2) },
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "other".to_owned(),
    };
    assert_eq!(
        env.service.authorize_write(&other_user, "a", &token).await,
        Err(PluginError::InvalidToken),
        "another user's claim is refused"
    );
    for bad in ["", "not-a-token", &token[..token.len() - 3]] {
        assert_eq!(
            env.service.authorize_write(&admin(), "a", bad).await,
            Err(PluginError::InvalidToken),
            "{bad:.12}"
        );
    }
    env.now.store(START + LIFETIME, Ordering::SeqCst);
    assert_eq!(
        env.service.authorize_write(&admin(), "a", &token).await,
        Err(PluginError::InvalidToken),
        "an expired claim is refused"
    );
}

#[tokio::test]
async fn a_claim_never_authorizes_a_caller_who_may_not_proxy_or_has_no_user() {
    let env = env();
    env.service
        .create(&admin(), draft("a", None))
        .await
        .unwrap();
    let token = env.service.auth_token(&admin(), "a").await.unwrap();
    let org = OrgId::new(Ulid::new());
    for who in [
        actor(Role::PlatformViewer, RoleScope::Platform),
        actor(Role::OrgAdmin, RoleScope::Org(org)),
    ] {
        assert_eq!(
            env.service.authorize_write(&who, "a", &token).await,
            Err(PluginError::Forbidden)
        );
    }
    let master = Actor {
        subject: Subject {
            caller: Caller::MasterKey,
            grants: vec![RoleGrant {
                role: Role::PlatformAdmin,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: "master".to_owned(),
    };
    assert_eq!(
        env.service.authorize_write(&master, "a", &token).await,
        Err(PluginError::Forbidden),
        "a claim names a user"
    );
}

#[tokio::test]
async fn the_configured_lifetime_body_cap_and_key_headers_are_honored() {
    let env = configured(10, 8, vec!["x-deployment-key".to_owned()]);
    let key = credential(&env, "key-of-a");
    env.service
        .create(&admin(), draft("a", Some(key)))
        .await
        .unwrap();

    let token = env.service.auth_token(&admin(), "a").await.unwrap();
    let claim = env
        .service
        .verify_token("a", &secret("key-of-a"), &token)
        .await
        .unwrap();
    assert_eq!(claim.exp, START + 10, "the lifetime is the configured one");
    env.now.store(START + 10, Ordering::SeqCst);
    assert_eq!(
        env.service
            .verify_token("a", &secret("key-of-a"), &token)
            .await,
        Err(PluginError::InvalidToken)
    );
    env.now.store(START, Ordering::SeqCst);

    assert_eq!(env.service.max_body_bytes(), 8);
    let mut big = write_request("a");
    big.body = Bytes::from_static(b"123456789");
    assert_eq!(
        env.service.proxy(&admin(), big).await,
        Err(PluginError::BadRequest)
    );
    let mut fits = write_request("a");
    fits.body = Bytes::from_static(b"12345678");
    fits.headers.push((
        "X-Deployment-Key".to_owned(),
        "deployment-secret".to_owned(),
    ));
    env.service.proxy(&admin(), fits).await.unwrap();
    let sent = env.upstream.sent.lock().unwrap().remove(0);
    assert!(!format!("{sent:?}").contains("deployment-secret"));
}
