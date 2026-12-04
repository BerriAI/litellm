//! The in-process identity directory (design §8.21.3, plan D5, D23): enabled providers with their
//! role mappings, the platform authentication settings, and every organization's authentication
//! policy and IP allowlist. It is rebuilt from PostgreSQL whenever the configuration snapshot is
//! invalidated, and a failed rebuild keeps the previous directory in force.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use arc_swap::ArcSwap;
use ipnet::IpNet;
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::login::OrgAuthPolicy;
use litellm_domain::identity::mapping::RoleMapping;
use litellm_domain::identity::provider::{ProviderConfig, ProviderKind, validate_config};
use litellm_domain::ids::{IdentityProviderId, OrgId};
use litellm_ports::identity::scope_of;
use litellm_ports::identity::{
    DirectoryRows, IdentityRepo, IdentityRepoError, OrgIdentityRow, ProviderMode, ProviderRow,
};
use tokio_util::sync::CancellationToken;

use crate::config::SnapshotHandle;

const RETRY_DELAY: Duration = Duration::from_secs(5);

/// An enabled provider with its config decoded by `validate_config` and its role mappings.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedProvider {
    pub row: ProviderRow,
    pub config: ProviderConfig,
    pub mappings: Vec<RoleMapping>,
}

struct Directory {
    generation: u64,
    providers: BTreeMap<IdentityProviderId, Arc<LoadedProvider>>,
    jwt: BTreeMap<(String, String), IdentityProviderId>,
    singletons: BTreeMap<ProviderKind, Arc<LoadedProvider>>,
    settings: Arc<AuthSettings>,
    orgs: BTreeMap<OrgId, OrgIdentityRow>,
}

struct Inner<R> {
    repo: R,
    current: ArcSwap<Directory>,
    reloads: AtomicU64,
}

pub struct IdentityDirectory<R> {
    inner: Arc<Inner<R>>,
}

impl<R> Clone for IdentityDirectory<R> {
    fn clone(&self) -> Self {
        IdentityDirectory {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<R: IdentityRepo> IdentityDirectory<R> {
    /// Reads the directory once; startup fails if the database cannot be read.
    pub async fn load(repo: R) -> Result<Self, IdentityRepoError> {
        let rows = repo.load_directory().await?;
        Ok(IdentityDirectory::from_rows(repo, rows))
    }

    /// A directory over `rows` already read; `reload` reads `repo` again.
    pub fn from_rows(repo: R, rows: DirectoryRows) -> Self {
        IdentityDirectory {
            inner: Arc::new(Inner {
                repo,
                current: ArcSwap::from_pointee(build(rows, 0)),
                reloads: AtomicU64::new(0),
            }),
        }
    }

    pub async fn reload(&self) -> Result<(), IdentityRepoError> {
        let rows = self.inner.repo.load_directory().await?;
        let generation = self.inner.reloads.fetch_add(1, Ordering::SeqCst) + 1;
        self.inner.current.store(Arc::new(build(rows, generation)));
        Ok(())
    }

    /// Rebuilds on every snapshot invalidation, and again every few seconds after a failed
    /// rebuild. The invalidation feed is subscribed before the first rebuild, so a change that
    /// commits meanwhile is not missed.
    pub async fn run(&self, snapshot: SnapshotHandle, shutdown: CancellationToken) {
        let mut invalidations = snapshot.subscribe_invalidations();
        let mut retry_in = Some(Duration::ZERO);
        loop {
            let woken = async {
                match retry_in {
                    Some(delay) => {
                        tokio::time::sleep(delay).await;
                        true
                    }
                    None => invalidations.changed().await.is_ok(),
                }
            };
            tokio::select! {
                () = shutdown.cancelled() => return,
                open = woken => {
                    if !open {
                        tracing::warn!("the invalidation feed closed; the identity directory stops following changes");
                        shutdown.cancelled().await;
                        return;
                    }
                }
            }
            retry_in = match self.reload().await {
                Ok(()) => None,
                Err(error) => {
                    tracing::warn!(%error, "identity directory reload failed; the previous directory stays in force");
                    Some(RETRY_DELAY)
                }
            };
        }
    }

    /// The repository the directory was built over, for lookups the directory does not cache.
    pub(crate) fn repo(&self) -> &R {
        &self.inner.repo
    }

    /// Counts the rebuilds: a value taken before a lookup is never newer than what the lookup saw,
    /// so a verdict cached under it is dropped by the next rebuild.
    pub fn generation(&self) -> u64 {
        self.inner.current.load().generation
    }

    pub fn provider(&self, id: IdentityProviderId) -> Option<Arc<LoadedProvider>> {
        self.inner.current.load().providers.get(&id).cloned()
    }

    /// Like [`IdentityDirectory::provider`], but only a provider that may authenticate or
    /// enrich: enabled and `Active`. Every authentication entry of the directory applies this
    /// one rule; `provider` also returns shadow rows for SCIM and by-id administration.
    pub fn active_provider(&self, id: IdentityProviderId) -> Option<Arc<LoadedProvider>> {
        self.provider(id).filter(|p| admits(p))
    }

    /// The organization's own enabled, `Active` OIDC or SAML provider (the lowest id when there are
    /// several): where its members sign in.
    pub fn org_sso_provider(&self, org: OrgId) -> Option<Arc<LoadedProvider>> {
        self.inner
            .current
            .load()
            .providers
            .values()
            .find(|p| {
                admits(p)
                    && p.row.owner_org == Some(org)
                    && matches!(p.row.kind, ProviderKind::Oidc | ProviderKind::Saml)
            })
            .cloned()
    }

    /// The platform's enabled, `Active` OIDC and SAML providers, by id.
    pub fn platform_login_providers(&self) -> Vec<Arc<LoadedProvider>> {
        self.inner
            .current
            .load()
            .providers
            .values()
            .filter(|p| {
                admits(p)
                    && p.row.owner_org.is_none()
                    && matches!(p.row.kind, ProviderKind::Oidc | ProviderKind::Saml)
            })
            .cloned()
            .collect()
    }

    /// The enabled JWT provider that accepts tokens of `issuer` for `audience`.
    pub fn jwt_provider_for(&self, issuer: &str, audience: &str) -> Option<Arc<LoadedProvider>> {
        let directory = self.inner.current.load();
        let id = directory
            .jwt
            .get(&(issuer.to_owned(), audience.to_owned()))?;
        directory.providers.get(id).cloned()
    }

    /// The active JWT providers of exactly `owner`: the gateway-wide ones for `None`, one
    /// organization's own for `Some` (the issuers a managed agent of that owner may trust).
    pub fn jwt_providers_of(&self, owner: Option<OrgId>) -> Vec<Arc<LoadedProvider>> {
        self.inner
            .current
            .load()
            .providers
            .values()
            .filter(|p| {
                admits(p) && p.row.owner_org == owner && matches!(p.config, ProviderConfig::Jwt(_))
            })
            .cloned()
            .collect()
    }

    /// Whether some enabled JWT provider accepts tokens of `issuer`, for whatever audience.
    pub fn jwt_issuer_known(&self, issuer: &str) -> bool {
        self.inner
            .current
            .load()
            .jwt
            .keys()
            .any(|(known, _)| known == issuer)
    }

    pub fn introspection(&self) -> Option<Arc<LoadedProvider>> {
        self.singleton(ProviderKind::Oauth2Introspection)
    }

    pub fn webhook(&self) -> Option<Arc<LoadedProvider>> {
        self.singleton(ProviderKind::CustomAuthWebhook)
    }

    pub fn sso_webhook(&self) -> Option<Arc<LoadedProvider>> {
        self.singleton(ProviderKind::CustomSsoWebhook)
    }

    pub fn trusted_header(&self) -> Option<Arc<LoadedProvider>> {
        self.singleton(ProviderKind::Oauth2Proxy)
    }

    pub fn auth_settings(&self) -> Arc<AuthSettings> {
        Arc::clone(&self.inner.current.load().settings)
    }

    /// The request headers the trusted proxy provider reads (its user, team and email headers);
    /// none without one.
    pub fn identity_header_names(&self) -> Vec<String> {
        match self.trusted_header().as_deref().map(|p| &p.config) {
            Some(ProviderConfig::Oauth2Proxy(cfg)) => std::iter::once(cfg.user_id_header.clone())
                .chain(cfg.team_header.clone())
                .chain(cfg.email_header.clone())
                .collect(),
            _ => Vec::new(),
        }
    }

    /// The request headers the custom authentication webhook may receive; none without one.
    pub fn webhook_header_names(&self) -> Vec<String> {
        match self.webhook().as_deref().map(|p| &p.config) {
            Some(ProviderConfig::AuthWebhook(cfg)) => cfg.header_allowlist.clone(),
            _ => Vec::new(),
        }
    }

    /// `None` when the organization is unknown to the directory, which callers treat as a
    /// missing policy and fail closed (E-T5-2).
    pub fn org_policy(&self, org: OrgId) -> Option<OrgAuthPolicy> {
        self.inner
            .current
            .load()
            .orgs
            .get(&org)
            .map(|o| o.auth_policy.clone())
    }

    /// The organization's IP allowlist: the outer `None` is an organization the directory does not
    /// know (callers fail closed), `Some(None)` an unconfigured layer.
    pub fn org_cidrs(&self, org: OrgId) -> Option<Option<Vec<IpNet>>> {
        self.inner
            .current
            .load()
            .orgs
            .get(&org)
            .map(|o| o.allowed_cidrs.clone())
    }

    fn singleton(&self, kind: ProviderKind) -> Option<Arc<LoadedProvider>> {
        self.inner.current.load().singletons.get(&kind).cloned()
    }
}

/// Whether a provider may authenticate, enrich a login or be selected by kind.
fn admits(p: &LoadedProvider) -> bool {
    p.row.enabled && p.row.mode == ProviderMode::Active
}

const SINGLETON_KINDS: [ProviderKind; 4] = [
    ProviderKind::Oauth2Introspection,
    ProviderKind::Oauth2Proxy,
    ProviderKind::CustomAuthWebhook,
    ProviderKind::CustomSsoWebhook,
];

fn build(rows: DirectoryRows, generation: u64) -> Directory {
    let mut mappings: BTreeMap<IdentityProviderId, Vec<RoleMapping>> = BTreeMap::new();
    for m in &rows.mappings {
        mappings
            .entry(m.provider_id)
            .or_default()
            .push(m.role_mapping());
    }
    let providers: BTreeMap<IdentityProviderId, Arc<LoadedProvider>> = rows
        .providers
        .into_iter()
        .filter_map(|row| {
            let config = validate_config(row.kind, scope_of(row.owner_org), &row.config)
                .inspect_err(|error| {
                    tracing::error!(provider = %row.id, kind = row.kind.name(), %error, "a stored provider config is invalid and the provider is skipped");
                })
                .ok()?;
            let mappings = mappings.remove(&row.id).unwrap_or_default();
            Some((
                row.id,
                Arc::new(LoadedProvider {
                    row,
                    config,
                    mappings,
                }),
            ))
        })
        .collect();
    let jwt = providers
        .values()
        .filter(|p| admits(p))
        .filter_map(|p| match &p.config {
            ProviderConfig::Jwt(c) => Some(((c.issuer.clone(), c.audience.clone()), p.row.id)),
            _ => None,
        })
        .collect();
    let mut singletons = BTreeMap::new();
    for p in providers
        .values()
        .filter(|p| admits(p) && p.row.owner_org.is_none() && SINGLETON_KINDS.contains(&p.row.kind))
    {
        if singletons.insert(p.row.kind, Arc::clone(p)).is_some() {
            tracing::warn!(kind = p.row.kind.name(), provider = %p.row.id, "more than one enabled platform provider of a single-instance kind; the last one by id wins");
        }
    }
    Directory {
        generation,
        providers,
        jwt,
        singletons,
        settings: Arc::new(rows.settings),
        orgs: rows.orgs.into_iter().map(|o| (o.org, o)).collect(),
    }
}
