//! The provider alias table and variant resolution (plan P5 Task 13, design §7.3.4).

use std::collections::{BTreeMap, BTreeSet};

use litellm_app::providers::aliases::{
    AliasError, AliasTable, AliasTarget, AliasedSource, CapabilitySwitches, Declared,
};
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_ports::config::{
    ConfigScope, ConfigSnapshotData, ConfigSubscription, CredentialRow, DeploymentRow,
    GlobalConfig, OrgConfig, OrgRow, PartialSnapshotData, RevisionVector, SnapshotError,
    SnapshotSource, SubscriptionEvent,
};
use litellm_ports::provider::{Protocol, ProviderId, ProviderRegistry, RegistryError};
use litellm_ports::secrets::{KekId, SealedRecord};
use ulid::Ulid;
use url::Url;

use crate::infra_providers::p5_services::{BASE, adapter};

fn adapter_named(id: &str) -> litellm_infra_providers_compat::adapter::CompatAdapter {
    adapter(&BASE.replace("id = \"mistral\"", &format!("id = \"{id}\"")))
}

fn pid(name: &str) -> ProviderId {
    ProviderId(name.to_owned())
}

fn declared(provider: &str, aliases: &[&str], variants: &[(&str, Protocol)]) -> Declared {
    Declared {
        provider: pid(provider),
        aliases: aliases
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<BTreeSet<_>>(),
        variants: variants
            .iter()
            .map(|(name, protocol)| ((*name).to_owned(), *protocol))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn registry(ids: &[&str]) -> ProviderRegistry {
    ProviderRegistry::new(ids.iter().map(|id| adapter_named(id).ports())).unwrap()
}

#[test]
fn alias_resolves_to_the_parent_adapter() {
    let table = AliasTable::from_adapters([declared("acme", &["acme_alt"], &[])]).unwrap();
    let registry = registry(&["acme", "other"])
        .with_aliases(table.providers())
        .unwrap();

    let by_alias = registry.resolve("acme_alt").unwrap();
    assert_eq!(by_alias.provider().id(), pid("acme"));
    assert_eq!(
        registry.resolve("acme").unwrap().provider().id(),
        pid("acme")
    );
    assert_eq!(
        table.target("acme_alt"),
        Some(&AliasTarget {
            provider: pid("acme"),
            protocol: None
        })
    );
}

#[test]
fn alias_never_creates_a_second_registry_entry() {
    let table = AliasTable::from_adapters([declared("acme", &["acme_alt"], &[])]).unwrap();
    let plain = registry(&["acme", "other"]);
    let before: Vec<ProviderId> = plain.ids().cloned().collect();

    let named = plain.with_aliases(table.providers()).unwrap();

    assert_eq!(named.ids().cloned().collect::<Vec<_>>(), before);
    let shadowing = registry(&["acme", "acme_alt"]).with_aliases(table.providers());
    assert_eq!(
        shadowing.err(),
        Some(RegistryError::AliasIsId("acme_alt".to_owned()))
    );
}

#[test]
fn alias_colliding_with_an_id_is_rejected() {
    let with_id = AliasTable::from_adapters([
        declared("acme", &["other"], &[]),
        declared("other", &[], &[]),
    ]);
    assert_eq!(with_id.err(), Some(AliasError::IsId("other".to_owned())));
}

#[test]
fn alias_declared_by_two_adapters_is_rejected() {
    let twice = AliasTable::from_adapters([
        declared("acme", &["shared"], &[]),
        declared("other", &["shared"], &[]),
    ]);
    assert_eq!(
        twice.err(),
        Some(AliasError::Duplicate("shared".to_owned()))
    );
}

#[test]
fn alias_of_an_unregistered_provider_is_rejected() {
    let unknown =
        registry(&["acme"]).with_aliases(BTreeMap::from([("ghost".to_owned(), pid("missing"))]));
    assert!(matches!(
        unknown.err(),
        Some(RegistryError::AliasTargetUnknown { .. })
    ));
}

#[test]
fn variant_protocol_selects_the_parent_native_protocol() {
    let table =
        AliasTable::from_adapters([declared("acme", &[], &[("acme_chat", Protocol::Chat)])])
            .unwrap();
    let registry = registry(&["acme"]).with_aliases(table.providers()).unwrap();

    let target = table.target("acme_chat").unwrap();
    assert_eq!(target.protocol, Some(Protocol::Chat));
    let ports = registry.resolve("acme_chat").unwrap();
    assert_eq!(ports.provider().id(), target.provider);
    assert!(ports.chat.is_some());
}

#[test]
fn unknown_name_resolves_to_none() {
    let table = AliasTable::from_adapters([declared("acme", &["acme_alt"], &[])]).unwrap();
    let registry = registry(&["acme"]).with_aliases(table.providers()).unwrap();
    assert!(registry.resolve("nope").is_none());
    assert!(table.target("nope").is_none());
}

struct Idle;

impl ConfigSubscription for Idle {
    fn next(&mut self) -> impl Future<Output = SubscriptionEvent> + Send {
        std::future::ready(SubscriptionEvent::Lost)
    }
}

struct Rows {
    full: ConfigSnapshotData,
    org: OrgId,
}

impl SnapshotSource for Rows {
    type Subscription = Idle;

    fn subscribe(&self) -> impl Future<Output = Result<Idle, SnapshotError>> + Send {
        std::future::ready(Ok(Idle))
    }

    fn load_full(&self) -> impl Future<Output = Result<ConfigSnapshotData, SnapshotError>> + Send {
        std::future::ready(Ok(self.full.clone()))
    }

    fn load_scopes(
        &self,
        _: &BTreeSet<ConfigScope>,
    ) -> impl Future<Output = Result<PartialSnapshotData, SnapshotError>> + Send {
        std::future::ready(Ok(PartialSnapshotData {
            revisions: self.full.revisions.clone(),
            global: Some(self.full.global.clone()),
            orgs: BTreeMap::from([(self.org, self.full.orgs.get(&self.org).cloned())]),
        }))
    }

    fn read_revisions(&self) -> impl Future<Output = Result<RevisionVector, SnapshotError>> + Send {
        std::future::ready(Ok(self.full.revisions.clone()))
    }
}

fn deployment_of(provider: &str, org: Option<OrgId>) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: org,
        provider: provider.to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse("https://upstream.example/v1").unwrap(),
        },
        upstream_model: "m".to_owned(),
        protocol: Some("chat".to_owned()),
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential_id: None,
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

fn credential_for(allowed: Option<&str>, org: Option<OrgId>) -> CredentialRow {
    CredentialRow {
        id: CredentialId::new(Ulid::new()),
        owner_org: org,
        owner_user_id: None,
        name: "cred".to_owned(),
        kind: CredentialKind::ApiKey,
        allowed_provider: allowed.map(str::to_owned),
        allowed_origins: Vec::new(),
        sealed: SealedRecord {
            kek_id: KekId("kek-1".to_owned()),
            wrapped_dek: b"wrapped".to_vec(),
            ciphertext: b"cipher".to_vec(),
        },
        version: 1,
    }
}

fn aliased_rows() -> (Rows, AliasTable) {
    let org = OrgId::new(Ulid::new());
    let global = GlobalConfig {
        deployments: vec![
            deployment_of("acme_alt", None),
            deployment_of("acme", None),
            deployment_of("unrelated", None),
        ],
        credentials: vec![
            credential_for(Some("acme_alt"), None),
            credential_for(Some("unrelated"), None),
            credential_for(None, None),
        ],
        model_groups: Vec::new(),
        active_catalog: None,
        active_beta_headers: None,
        kek: None,
        overrides_revision: 0,
        price_overrides: None,
        mcp: Default::default(),
        guardrails: Default::default(),
        policies: Default::default(),
        router_profiles: Vec::new(),
    };
    let org_config = OrgConfig {
        org: OrgRow {
            id: org,
            name: "org".to_owned(),
            limit_policy: None,
            version: 1,
            allowed_models: Vec::new(),
            end_user_auto_create: false,
            end_user_cap: 0,
            end_user_default_policy: None,
            blocked_end_users: Default::default(),
            logging_policy: None,
            request_log_retention_days: None,
            search_tool_deny_by_default: false,
            is_system: false,
        },
        teams: Vec::new(),
        model_groups: Vec::new(),
        deployments: vec![deployment_of("acme_alt", Some(org))],
        credentials: vec![credential_for(Some("acme_alt"), Some(org))],
        projects: Vec::new(),
        tags: Vec::new(),
        grants: Vec::new(),
        mcp: Default::default(),
        guardrails: Default::default(),
        policies: Default::default(),
        router_profiles: Vec::new(),
    };
    let full = ConfigSnapshotData {
        revisions: RevisionVector::default(),
        global,
        orgs: BTreeMap::from([(org, org_config)]),
    };
    let table = AliasTable::from_adapters([declared("acme", &["acme_alt"], &[])]).unwrap();
    (Rows { full, org }, table)
}

fn providers_of(global: &GlobalConfig) -> Vec<&str> {
    global
        .deployments
        .iter()
        .map(|row| row.provider.as_str())
        .collect()
}

fn allowed_of(credentials: &[CredentialRow]) -> Vec<Option<&str>> {
    credentials
        .iter()
        .map(|row| row.allowed_provider.as_deref())
        .collect()
}

#[tokio::test]
async fn a_full_load_names_every_provider_by_its_id_in_both_scopes() {
    let (rows, table) = aliased_rows();
    let org = rows.org;
    let source = AliasedSource::new(rows, table);
    let data = source.load_full().await.unwrap();
    assert_eq!(providers_of(&data.global), ["acme", "acme", "unrelated"]);
    assert_eq!(
        allowed_of(&data.global.credentials),
        [Some("acme"), Some("unrelated"), None]
    );
    let org = &data.orgs[&org];
    assert_eq!(org.deployments[0].provider, "acme");
    assert_eq!(org.credentials[0].allowed_provider.as_deref(), Some("acme"));
    assert_eq!(org.deployments[0].protocol.as_deref(), Some("chat"));
}

#[tokio::test]
async fn a_partial_load_names_every_provider_by_its_id_in_both_scopes() {
    let (rows, table) = aliased_rows();
    let org = rows.org;
    let source = AliasedSource::new(rows, table);
    let data = source
        .load_scopes(&BTreeSet::from([
            ConfigScope::Global,
            ConfigScope::Org(org),
        ]))
        .await
        .unwrap();
    let global = data.global.unwrap();
    assert_eq!(providers_of(&global), ["acme", "acme", "unrelated"]);
    assert_eq!(
        allowed_of(&global.credentials),
        [Some("acme"), Some("unrelated"), None]
    );
    let org = data.orgs[&org].as_ref().unwrap();
    assert_eq!(org.deployments[0].provider, "acme");
    assert_eq!(org.credentials[0].allowed_provider.as_deref(), Some("acme"));
}

/// Rows with a guardrail mount and a router profile in both scopes, to see what a switch removes.
fn switchable_rows() -> (Rows, AliasTable) {
    use litellm_domain::ids::{GuardrailId, RouterProfileId};
    use litellm_ports::config::{GuardrailMountRow, MountScope, RouterProfileRow};
    let (mut rows, table) = aliased_rows();
    let org = rows.org;
    let mount = |scope| GuardrailMountRow {
        scope,
        guardrail: GuardrailId::new(Ulid::new()),
    };
    let profile = |owner_org| RouterProfileRow {
        id: RouterProfileId::new(Ulid::new()),
        owner_org,
        name: "auto".to_owned(),
        kind: litellm_domain::smart_routing::profile::RouterKind::Semantic,
        config: None,
        default_target: None,
        tags: Vec::new(),
        version: 1,
    };
    rows.full
        .global
        .guardrails
        .mounts
        .push(mount(MountScope::Org(org)));
    rows.full.global.router_profiles.push(profile(None));
    let config = rows.full.orgs.get_mut(&org).unwrap();
    config.guardrails.mounts.push(mount(MountScope::Org(org)));
    config.router_profiles.push(profile(Some(org)));
    (rows, table)
}

#[tokio::test]
async fn everything_is_on_unless_a_switch_says_otherwise() {
    let (rows, table) = switchable_rows();
    let org = rows.org;
    let switches = CapabilitySwitches::new(Vec::new(), &table, true, true);
    let data = AliasedSource::new(rows, table)
        .with_switches(switches)
        .load_full()
        .await
        .unwrap();
    assert_eq!(data.global.deployments.len(), 3);
    assert_eq!(data.global.guardrails.mounts.len(), 1);
    assert_eq!(data.global.router_profiles.len(), 1);
    assert_eq!(data.orgs[&org].guardrails.mounts.len(), 1);
    assert_eq!(data.orgs[&org].router_profiles.len(), 1);
}

#[tokio::test]
async fn a_disabled_provider_leaves_only_its_own_deployments_in_both_scopes_and_both_load_paths() {
    let (rows, table) = switchable_rows();
    let org = rows.org;
    // Named by an alias: the provider it stands for is switched off, nothing else.
    let switches = CapabilitySwitches::new(["acme_alt".to_owned()], &table, true, true);
    let source = AliasedSource::new(rows, table).with_switches(switches);
    let full = source.load_full().await.unwrap();
    assert_eq!(providers_of(&full.global), ["unrelated"]);
    assert!(full.orgs[&org].deployments.is_empty());
    assert_eq!(full.global.guardrails.mounts.len(), 1);
    assert_eq!(full.global.router_profiles.len(), 1);
    let partial = source
        .load_scopes(&BTreeSet::from([
            ConfigScope::Global,
            ConfigScope::Org(org),
        ]))
        .await
        .unwrap();
    assert_eq!(providers_of(&partial.global.unwrap()), ["unrelated"]);
    assert!(partial.orgs[&org].as_ref().unwrap().deployments.is_empty());
}

#[tokio::test]
async fn switching_guardrails_off_removes_only_the_guardrails() {
    let (rows, table) = switchable_rows();
    let org = rows.org;
    let switches = CapabilitySwitches::new(Vec::new(), &table, false, true);
    let data = AliasedSource::new(rows, table)
        .with_switches(switches)
        .load_full()
        .await
        .unwrap();
    assert!(data.global.guardrails.mounts.is_empty());
    assert!(data.orgs[&org].guardrails.mounts.is_empty());
    assert_eq!(data.global.deployments.len(), 3);
    assert_eq!(data.global.router_profiles.len(), 1);
}

#[tokio::test]
async fn switching_smart_routing_off_removes_only_the_router_profiles() {
    let (rows, table) = switchable_rows();
    let org = rows.org;
    let switches = CapabilitySwitches::new(Vec::new(), &table, true, false);
    let data = AliasedSource::new(rows, table)
        .with_switches(switches)
        .load_full()
        .await
        .unwrap();
    assert!(data.global.router_profiles.is_empty());
    assert!(data.orgs[&org].router_profiles.is_empty());
    assert_eq!(data.global.deployments.len(), 3);
    assert_eq!(data.global.guardrails.mounts.len(), 1);
}
