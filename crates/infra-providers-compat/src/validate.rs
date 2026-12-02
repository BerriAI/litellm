//! The built-in spec set (§7.4.1): the compiled-in specs validated with the built-in hooks. The
//! validator itself is in `infra-providers-core`.

use std::collections::BTreeMap;
use std::sync::Arc;

use litellm_infra_providers_core::quirks::QuirkRegistry;
use litellm_infra_providers_core::spec::{
    Family, KnownIds, ProviderSpec, SpecError, ValidatedSpec,
};
use litellm_ports::catalog::StoredSpec;

pub use litellm_infra_providers_core::validate::*;

use crate::BUILTIN_SPECS;
use crate::quirks::builtin_registry;
use crate::services::SERVICE_IMPLS;

/// A built-in spec that fails `validate`, or whose `id` is not the one it is listed under.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("built-in spec `{id}` is invalid: {errors:?}")]
pub struct BuiltinSpecError {
    pub id: &'static str,
    pub errors: Vec<SpecError>,
}

/// Validated specs by id, each with the text it was loaded from and whether this crate serves it.
#[derive(Debug, Clone, Default)]
pub struct SpecSet {
    specs: BTreeMap<String, (Arc<ValidatedSpec>, &'static str, bool)>,
}

impl SpecSet {
    /// Validates `BUILTIN_SPECS`; every id and alias must be unique. A `compat_config` spec, or one whose hook is in
    /// `builtin_registry()` is served by this crate. Any other is validated with `native`, the
    /// hooks of the crate that serves it, and is pinned but not listed by `iter`.
    pub fn builtin(
        tokenizers: &[&'static str],
        native: &QuirkRegistry,
    ) -> Result<SpecSet, BuiltinSpecError> {
        BUILTIN_SPECS
            .iter()
            .try_fold(SpecSet::default(), |mut set, &(id, text)| {
                let invalid = |errors| BuiltinSpecError { id, errors };
                let spec = ProviderSpec::from_toml(text).map_err(|e| invalid(vec![e]))?;
                if spec.id != id {
                    return Err(invalid(vec![SpecError::InvalidId(spec.id)]));
                }
                let served = spec.family == Family::CompatConfig
                    || spec
                        .quirks
                        .as_deref()
                        .is_some_and(|hook| builtin_registry().contains_key(hook));
                let registry = if served { builtin_registry() } else { native };
                let known = KnownIds::new(set.names());
                let valid = validate(spec, &known, tokenizers, registry).map_err(invalid)?;
                let unserved = validate_services(valid.spec(), &SERVICE_IMPLS);
                if !unserved.is_empty() {
                    return Err(invalid(unserved));
                }
                set.specs
                    .insert(id.to_owned(), (Arc::new(valid), text, served));
                Ok(set)
            })
    }

    fn names(&self) -> Vec<String> {
        self.specs
            .values()
            .flat_map(|(spec, _, _)| {
                std::iter::once(spec.spec().id.clone()).chain(spec.spec().aliases.iter().cloned())
            })
            .collect()
    }

    /// The ids and aliases of the set, which an appended spec may not take.
    pub fn known(&self) -> KnownIds {
        KnownIds::new(self.names())
    }

    pub fn get(&self, id: &str) -> Option<&Arc<ValidatedSpec>> {
        self.specs.get(id).map(|(spec, _, _)| spec)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<ValidatedSpec>> {
        self.specs
            .values()
            .filter(|(_, _, served)| *served)
            .map(|(spec, _, _)| spec)
    }

    /// The `(id, hash, text)` rows a catalog activation pins (D28, P-6).
    pub fn stored(&self) -> Vec<StoredSpec> {
        self.specs
            .iter()
            .map(|(id, (spec, text, _))| StoredSpec {
                spec_id: id.clone(),
                spec_hash: spec.hash(),
                content: (*text).to_owned(),
            })
            .collect()
    }
}
