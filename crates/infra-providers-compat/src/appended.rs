//! The specs appended from `providers.spec_dirs` as served now (design §7.4.6, plan P5 Task 12).
//! The adapters are built once, from the specs loaded at startup; a later [`AppendedSpecs::refresh`]
//! keeps the served view current: which names a spec serves and which spec carries an attestation.
//! A changed or new spec gets its adapter at the next start.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use litellm_infra_providers_core::spec::KnownIds;
use litellm_ports::catalog::StoredSpec;
use litellm_ports::provider::ProviderRegistry;
use litellm_ports::spec_attestation::{AttestedSpec, ServedSpecs};

use crate::quirks::builtin_registry;
use crate::spec_loader::{self, LoadReport, LoadedSpecs};
use crate::validate::SpecSet;

pub struct AppendedSpecs {
    dirs: Vec<PathBuf>,
    builtin_known: KnownIds,
    tokenizers: Vec<&'static str>,
    /// The ids and aliases the adapters were built for.
    adapters: Mutex<BTreeSet<String>>,
    registry: OnceLock<Arc<ProviderRegistry>>,
    current: Mutex<LoadedSpecs>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl AppendedSpecs {
    /// Loads the directories with no attestation known yet: an `attested` spec is served as
    /// unattested until [`AppendedSpecs::refresh`] has read the attestations.
    pub fn load(
        dirs: &[PathBuf],
        builtin: &SpecSet,
        tokenizers: Vec<&'static str>,
    ) -> Arc<AppendedSpecs> {
        let builtin_known = builtin.known();
        let (loaded, _) = spec_loader::load(
            dirs,
            &builtin_known,
            &tokenizers,
            builtin_registry(),
            &|_, _| false,
            &LoadedSpecs::default(),
        );
        Arc::new(AppendedSpecs {
            dirs: dirs.to_vec(),
            builtin_known,
            tokenizers,
            adapters: Mutex::new(BTreeSet::new()),
            registry: OnceLock::new(),
            current: Mutex::new(loaded),
        })
    }

    pub fn loaded(&self) -> LoadedSpecs {
        lock(&self.current).clone()
    }

    /// The rows an activated price catalog pins.
    pub fn stored(&self) -> Vec<StoredSpec> {
        lock(&self.current).stored()
    }

    /// Every loaded spec's id with its aliases, for the alias table.
    pub fn aliases(&self) -> Vec<(String, BTreeSet<String>)> {
        lock(&self.current)
            .iter()
            .map(|spec| (spec.spec().id.clone(), spec.spec().aliases.clone()))
            .collect()
    }

    /// Records which names the built adapters serve and hands over the registry they are in.
    pub fn built(&self, registry: &Arc<ProviderRegistry>) {
        *lock(&self.adapters) = lock(&self.current).names();
        if self.registry.set(Arc::clone(registry)).is_err() {
            tracing::debug!("the adapter registry was already handed over; keeping the first");
        }
    }

    /// Reads the directories again with the attestations in force. The ids of the built-in
    /// adapters, native ones included, stay unavailable to a file.
    pub fn refresh(&self, attested: &BTreeSet<(String, [u8; 32])>) -> LoadReport {
        let adapters = lock(&self.adapters).clone();
        let known = match self.registry.get() {
            Some(registry) => self.builtin_known.with(
                registry
                    .ids()
                    .map(|id| id.0.clone())
                    .filter(|id| !adapters.contains(id)),
            ),
            None => self.builtin_known.clone(),
        };
        let mut current = lock(&self.current);
        let (loaded, report) = spec_loader::load(
            &self.dirs,
            &known,
            &self.tokenizers,
            builtin_registry(),
            &|id, hash| attested.contains(&(id.to_owned(), *hash)),
            &current,
        );
        *current = loaded;
        report
    }
}

impl ServedSpecs for AppendedSpecs {
    fn attested(&self, name: &str) -> Option<AttestedSpec> {
        lock(&self.current).attested(name)
    }

    fn serves(&self, provider: &str) -> bool {
        lock(&self.current).names().contains(provider) || !lock(&self.adapters).contains(provider)
    }
}
