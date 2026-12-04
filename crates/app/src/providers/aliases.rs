//! Provider aliases and variants (plan P5 Task 13, design §7.3.4): a name that stands for another
//! provider, optionally with a native protocol. The table is the only place an alias exists, it
//! never creates a registry entry of its own.

use std::collections::{BTreeMap, BTreeSet};

use litellm_ports::config::{
    ConfigScope, ConfigSnapshotData, CredentialRow, DeploymentRow, GlobalConfig, GuardrailConfigs,
    OrgConfig, PartialSnapshotData, RevisionVector, SnapshotError, SnapshotSource,
};
use litellm_ports::provider::{Protocol, ProviderId};

/// What an alias stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasTarget {
    pub provider: ProviderId,
    /// The protocol a variant selects of the parent, `None` for a plain alias.
    pub protocol: Option<Protocol>,
}

/// One adapter's declared names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declared {
    pub provider: ProviderId,
    pub aliases: BTreeSet<String>,
    pub variants: BTreeMap<String, Protocol>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AliasError {
    #[error("alias `{0}` is also a provider id")]
    IsId(String),
    #[error("alias `{0}` is declared twice")]
    Duplicate(String),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AliasTable {
    targets: BTreeMap<String, AliasTarget>,
}

impl AliasTable {
    /// The names `adapters` declare. A name equal to any provider id of `adapters`, or declared
    /// twice, is refused.
    pub fn from_adapters(
        adapters: impl IntoIterator<Item = Declared>,
    ) -> Result<AliasTable, AliasError> {
        let adapters: Vec<Declared> = adapters.into_iter().collect();
        let ids: BTreeSet<&str> = adapters.iter().map(|d| d.provider.0.as_str()).collect();
        let mut targets = BTreeMap::new();
        for declared in &adapters {
            let plain = declared.aliases.iter().map(|name| (name, None));
            let variants = declared
                .variants
                .iter()
                .map(|(name, protocol)| (name, Some(*protocol)));
            for (name, protocol) in plain.chain(variants) {
                if ids.contains(name.as_str()) {
                    return Err(AliasError::IsId(name.clone()));
                }
                let target = AliasTarget {
                    provider: declared.provider.clone(),
                    protocol,
                };
                if targets.insert(name.clone(), target).is_some() {
                    return Err(AliasError::Duplicate(name.clone()));
                }
            }
        }
        Ok(AliasTable { targets })
    }

    pub fn target(&self, name: &str) -> Option<&AliasTarget> {
        self.targets.get(name)
    }

    fn canonical(&self, name: &str) -> Option<String> {
        self.target(name).map(|target| target.provider.0.clone())
    }

    /// The provider each name stands for, to give to `ProviderRegistry::with_aliases`.
    pub fn providers(&self) -> BTreeMap<String, ProviderId> {
        self.targets
            .iter()
            .map(|(name, target)| (name.clone(), target.provider.clone()))
            .collect()
    }
}

/// The names the built-in adapters answer to besides their spec aliases: the variant rows of the
/// ledger. Each parent serves the variant's route natively, so a variant is a plain alias of it.
pub fn builtin_aliases() -> Vec<Declared> {
    const NAMES: [(&str, &[&str]); 8] = [
        ("openai", &["aiohttp_openai", "text-completion-openai"]),
        ("azure", &["azure_text"]),
        ("cohere", &["cohere_chat"]),
        ("ollama", &["ollama_chat"]),
        ("azure_ai", &["azure_ai/doc-intelligence"]),
        ("vertex_ai", &["vertex_ai_beta"]),
        ("azure_ai_agents", &["azure_ai/agents"]),
        ("vertex_ai_agent_engine", &["vertex_ai/agent_engine"]),
    ];
    NAMES
        .into_iter()
        .map(|(provider, aliases)| Declared {
            provider: ProviderId(provider.to_owned()),
            aliases: aliases.iter().map(|name| (*name).to_owned()).collect(),
            variants: BTreeMap::new(),
        })
        .collect()
}

/// A snapshot source whose deployments and credentials name each provider by its id: a stored
/// alias is replaced by the provider it stands for before anything reads the snapshot.
pub struct AliasedSource<S> {
    inner: S,
    table: AliasTable,
    switches: CapabilitySwitches,
}

/// The capabilities the bootstrap configuration switched off (design 13, "功能开关"), applied to the
/// snapshot like the aliases: what is off is absent from the snapshot, so a request never reaches
/// admission with it. The default is everything on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilitySwitches {
    /// Provider ids whose deployments are left out.
    disabled_providers: BTreeSet<String>,
    /// `false` leaves the guardrail instances and mounts out.
    guardrails: bool,
    /// `false` leaves the router profiles (smart routing) out.
    smart_routing: bool,
}

impl Default for CapabilitySwitches {
    fn default() -> CapabilitySwitches {
        CapabilitySwitches {
            disabled_providers: BTreeSet::new(),
            guardrails: true,
            smart_routing: true,
        }
    }
}

impl CapabilitySwitches {
    /// `disabled` may name a provider by an alias; it is switched off by its provider id.
    pub fn new(
        disabled: impl IntoIterator<Item = String>,
        table: &AliasTable,
        guardrails: bool,
        smart_routing: bool,
    ) -> CapabilitySwitches {
        CapabilitySwitches {
            disabled_providers: disabled
                .into_iter()
                .map(|name| table.canonical(&name).unwrap_or(name))
                .collect(),
            guardrails,
            smart_routing,
        }
    }
}

impl<S> AliasedSource<S> {
    pub fn new(inner: S, table: AliasTable) -> AliasedSource<S> {
        AliasedSource {
            inner,
            table,
            switches: CapabilitySwitches::default(),
        }
    }

    /// Applies `switches` to every snapshot this source loads.
    pub fn with_switches(mut self, switches: CapabilitySwitches) -> AliasedSource<S> {
        self.switches = switches;
        self
    }

    fn deployment(&self, row: &mut DeploymentRow) {
        if let Some(provider) = self.table.canonical(&row.provider) {
            row.provider = provider;
        }
    }

    fn credential(&self, row: &mut CredentialRow) {
        if let Some(provider) = row
            .allowed_provider
            .as_deref()
            .and_then(|name| self.table.canonical(name))
        {
            row.allowed_provider = Some(provider);
        }
    }

    fn global(&self, config: &mut GlobalConfig) {
        config
            .deployments
            .iter_mut()
            .for_each(|row| self.deployment(row));
        config
            .credentials
            .iter_mut()
            .for_each(|row| self.credential(row));
        config
            .deployments
            .retain(|row| !self.switches.disabled_providers.contains(&row.provider));
        if !self.switches.guardrails {
            config.guardrails = GuardrailConfigs::default();
        }
        if !self.switches.smart_routing {
            config.router_profiles.clear();
        }
    }

    fn org(&self, config: &mut OrgConfig) {
        config
            .deployments
            .iter_mut()
            .for_each(|row| self.deployment(row));
        config
            .credentials
            .iter_mut()
            .for_each(|row| self.credential(row));
        config
            .deployments
            .retain(|row| !self.switches.disabled_providers.contains(&row.provider));
        if !self.switches.guardrails {
            config.guardrails = GuardrailConfigs::default();
        }
        if !self.switches.smart_routing {
            config.router_profiles.clear();
        }
    }
}

impl<S: SnapshotSource> SnapshotSource for AliasedSource<S> {
    type Subscription = S::Subscription;

    fn subscribe(&self) -> impl Future<Output = Result<Self::Subscription, SnapshotError>> + Send {
        self.inner.subscribe()
    }

    async fn load_full(&self) -> Result<ConfigSnapshotData, SnapshotError> {
        let mut data = self.inner.load_full().await?;
        self.global(&mut data.global);
        data.orgs.values_mut().for_each(|org| self.org(org));
        Ok(data)
    }

    async fn load_scopes(
        &self,
        scopes: &BTreeSet<ConfigScope>,
    ) -> Result<PartialSnapshotData, SnapshotError> {
        let mut data = self.inner.load_scopes(scopes).await?;
        if let Some(global) = data.global.as_mut() {
            self.global(global);
        }
        data.orgs
            .values_mut()
            .flatten()
            .for_each(|org| self.org(org));
        Ok(data)
    }

    fn read_revisions(&self) -> impl Future<Output = Result<RevisionVector, SnapshotError>> + Send {
        self.inner.read_revisions()
    }
}
