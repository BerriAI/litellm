//! The specs appended from `providers.spec_dirs` as served now (design §7.4.6, plan P5 Task 12).
//! The adapters are built once, from the specs loaded at startup; a later [`AppendedSpecs::refresh`]
//! keeps the served view current: which names a spec serves and which spec carries an attestation.
//! A changed or new spec gets its adapter at the next start. Until then the attestation a contract
//! breach is charged to is the one of the spec the running adapter was built from, never the one
//! of a file that changed since.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use litellm_infra_providers_core::bound::CapTrust;
use litellm_infra_providers_core::spec::{KnownIds, Trust};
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
    /// The specs the adapters were built from, with the trust they had then.
    running: Mutex<LoadedSpecs>,
    /// The running attested specs whose attestation is no longer in force (breached).
    breached: Mutex<BTreeSet<AttestedSpec>>,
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
            running: Mutex::new(LoadedSpecs::default()),
            breached: Mutex::new(BTreeSet::new()),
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

    /// Records the specs the adapters were built from and hands over the registry they are in.
    pub fn built(&self, registry: &Arc<ProviderRegistry>) {
        *lock(&self.running) = lock(&self.current).clone();
        if self.registry.set(Arc::clone(registry)).is_err() {
            tracing::debug!("the adapter registry was already handed over; keeping the first");
        }
    }

    /// Reads the directories again with the attestations in force. The ids of the built-in
    /// adapters, native ones included, stay unavailable to a file. A running attested spec whose
    /// attestation is no longer in force is breached from this read on: its adapters stop
    /// trusting its output cap ([用户裁定 2026-12-06：ruling 88]), and the report lists it once.
    pub fn refresh(&self, attested: &BTreeSet<(String, [u8; 32])>) -> LoadReport {
        let adapters = lock(&self.running).names();
        let known = match self.registry.get() {
            Some(registry) => self.builtin_known.with(
                registry
                    .ids()
                    .map(|id| id.0.clone())
                    .filter(|id| !adapters.contains(id)),
            ),
            None => self.builtin_known.clone(),
        };
        let mut report = {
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
        };
        let now_breached: BTreeSet<AttestedSpec> = lock(&self.running)
            .iter()
            .filter(|spec| spec.spec().trust == Trust::Attested)
            .map(|spec| (spec.spec().id.clone(), spec.hash()))
            .filter(|running| !attested.contains(running))
            .collect();
        let mut breached = lock(&self.breached);
        report.breached = now_breached
            .difference(&breached)
            .map(|(id, _)| id.clone())
            .collect();
        *breached = now_breached;
        report
    }
}

impl CapTrust for AppendedSpecs {
    /// The output cap of the running spec `spec_id` at `hash` is trusted until its attestation is
    /// read as breached; the same running set answers [`ServedSpecs::attested`].
    fn cap_trusted(&self, spec_id: &str, hash: &[u8; 32]) -> bool {
        !lock(&self.breached).contains(&(spec_id.to_owned(), *hash))
    }
}

impl ServedSpecs for AppendedSpecs {
    /// The attested spec a running adapter under `name` was built from: a spec whose file changed
    /// since keeps answering with the hash that adapter runs, and a name with no adapter yet has
    /// none.
    fn attested(&self, name: &str) -> Option<AttestedSpec> {
        lock(&self.running).attested(name)
    }

    fn serves(&self, provider: &str) -> bool {
        lock(&self.current).names().contains(provider)
            || !lock(&self.running).names().contains(provider)
    }
}
