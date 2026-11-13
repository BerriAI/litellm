//! Provider aliases and variants (plan P5 Task 13, design §7.3.4): a name that stands for another
//! provider, optionally with a native protocol. The table is the only place an alias exists, it
//! never creates a registry entry of its own.

use std::collections::{BTreeMap, BTreeSet};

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

    /// The provider each name stands for, to give to `ProviderRegistry::with_aliases`.
    pub fn providers(&self) -> BTreeMap<String, ProviderId> {
        self.targets
            .iter()
            .map(|(name, target)| (name.clone(), target.provider.clone()))
            .collect()
    }
}
