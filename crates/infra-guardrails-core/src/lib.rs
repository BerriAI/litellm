#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared plumbing of guardrail drivers: the driver registry, the vendor HTTP helper, the JSON
//! verdict envelope and what native drivers share (design §8.20.4, §8.20.9). Vendor families
//! depend on this crate and never on each other.

pub mod config;
pub mod envelope;
pub mod native;
pub mod vendor_http;

use std::collections::HashMap;
use std::sync::Arc;

use litellm_ports::egress::GuardrailRegistry;
use litellm_ports::guardrail::GuardrailDriver;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("guardrail driver name `{0}` is registered twice")]
pub struct DuplicateDriverName(pub String);

/// The composition root's registry: every id, alias and legacy name resolves to one driver.
#[derive(Default)]
pub struct StaticGuardrailRegistry {
    drivers: HashMap<&'static str, Arc<dyn GuardrailDriver>>,
}

impl StaticGuardrailRegistry {
    pub fn new() -> StaticGuardrailRegistry {
        StaticGuardrailRegistry::default()
    }

    pub fn register(
        mut self,
        names: &[&'static str],
        driver: Arc<dyn GuardrailDriver>,
    ) -> Result<StaticGuardrailRegistry, DuplicateDriverName> {
        for name in names {
            if self.drivers.insert(*name, Arc::clone(&driver)).is_some() {
                return Err(DuplicateDriverName((*name).to_owned()));
            }
        }
        Ok(self)
    }
}

impl GuardrailRegistry for StaticGuardrailRegistry {
    fn driver(&self, id: &str) -> Option<Arc<dyn GuardrailDriver>> {
        self.drivers.get(id).cloned()
    }
}
