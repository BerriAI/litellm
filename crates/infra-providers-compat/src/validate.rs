//! The built-in spec set (§7.4.1): the compiled-in specs validated with the built-in hooks. The
//! validator itself is in `infra-providers-core`.

use std::collections::BTreeMap;
use std::sync::Arc;

use litellm_infra_providers_core::spec::{KnownIds, ProviderSpec, SpecError, ValidatedSpec};
use litellm_ports::catalog::StoredSpec;

pub use litellm_infra_providers_core::validate::*;

use crate::BUILTIN_SPECS;
use crate::quirks::builtin_registry;

/// A built-in spec that fails `validate`, or whose `id` is not the one it is listed under.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("built-in spec `{id}` is invalid: {errors:?}")]
pub struct BuiltinSpecError {
    pub id: &'static str,
    pub errors: Vec<SpecError>,
}

/// Validated specs by id, each with the text it was loaded from.
#[derive(Debug, Clone, Default)]
pub struct SpecSet {
    specs: BTreeMap<String, (Arc<ValidatedSpec>, &'static str)>,
}

impl SpecSet {
    /// Validates `BUILTIN_SPECS` with `builtin_registry()`; every id and alias must be unique.
    pub fn builtin(tokenizers: &[&'static str]) -> Result<SpecSet, BuiltinSpecError> {
        BUILTIN_SPECS
            .iter()
            .try_fold(SpecSet::default(), |mut set, &(id, text)| {
                let invalid = |errors| BuiltinSpecError { id, errors };
                let spec = ProviderSpec::from_toml(text).map_err(|e| invalid(vec![e]))?;
                if spec.id != id {
                    return Err(invalid(vec![SpecError::InvalidId(spec.id)]));
                }
                let known = KnownIds::new(set.names());
                let valid =
                    validate(spec, &known, tokenizers, builtin_registry()).map_err(invalid)?;
                set.specs.insert(id.to_owned(), (Arc::new(valid), text));
                Ok(set)
            })
    }

    fn names(&self) -> Vec<String> {
        self.specs
            .values()
            .flat_map(|(spec, _)| {
                std::iter::once(spec.spec().id.clone()).chain(spec.spec().aliases.iter().cloned())
            })
            .collect()
    }

    pub fn get(&self, id: &str) -> Option<&Arc<ValidatedSpec>> {
        self.specs.get(id).map(|(spec, _)| spec)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<ValidatedSpec>> {
        self.specs.values().map(|(spec, _)| spec)
    }

    /// The `(id, hash, text)` rows a catalog activation pins (D28, P-6).
    pub fn stored(&self) -> Vec<StoredSpec> {
        self.specs
            .iter()
            .map(|(id, (spec, text))| StoredSpec {
                spec_id: id.clone(),
                spec_hash: spec.hash(),
                content: (*text).to_owned(),
            })
            .collect()
    }
}
