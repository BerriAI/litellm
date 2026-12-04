//! The provider specs in force, read from the active price catalog version that pins them
//! (design §7.4.3, D28): what an attestation must name the hash of.

use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::spec_attestation::{ActiveSpecs, AttestationError, SpecInfo, SpecTrust};

use crate::spec::{ProviderSpec, Trust};

/// The specs pinned to the active price catalog version of `store`.
pub struct CatalogActiveSpecs<C> {
    store: C,
}

impl<C: CatalogStore> CatalogActiveSpecs<C> {
    pub fn new(store: C) -> Self {
        Self { store }
    }
}

fn trust_of(text: &str) -> SpecTrust {
    match ProviderSpec::from_toml(text).map(|spec| spec.trust) {
        Ok(Trust::Builtin) => SpecTrust::Builtin,
        Ok(Trust::Attested) => SpecTrust::Attested,
        // A pinned text that no longer parses vouches for nothing.
        Ok(Trust::Unverified) | Err(_) => SpecTrust::Unverified,
    }
}

impl<C: CatalogStore> ActiveSpecs for CatalogActiveSpecs<C> {
    async fn active(&self) -> Result<Vec<SpecInfo>, AttestationError> {
        let persistence =
            |error: &dyn std::fmt::Display| AttestationError::Persistence(error.to_string());
        let Some(version) = self
            .store
            .active(DocKind::PriceCatalog)
            .await
            .map_err(|e| persistence(&e))?
        else {
            return Ok(Vec::new());
        };
        let specs = self
            .store
            .specs_of(version.id)
            .await
            .map_err(|e| persistence(&e))?;
        Ok(specs
            .into_iter()
            .map(|spec| SpecInfo {
                trust: trust_of(&spec.content),
                id: spec.spec_id,
                hash: spec.spec_hash,
            })
            .collect())
    }
}
