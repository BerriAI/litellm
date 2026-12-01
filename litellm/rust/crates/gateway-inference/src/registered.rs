//! The cost map the gateway prices over, as Python's `litellm.model_cost` holds it once the router has registered
//! every deployment: the installed cost map with each deployment's rows written on top, the row under its id and the
//! rows it shares under its backend model's keys.
//!
//! A gateway's deployments do not change while it serves, since a reload builds a new gateway, so the rows depend on
//! the installed cost map alone. [`Registered`] is built beside the `Arc` of the map it read and built again once a
//! newer map is installed, as Python registers every deployment again after a cost map reload.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use litellm_model_catalog::{Catalog, CatalogView, CostMap, LoweredRow, wire::Fields};
use litellm_router_core::Deployment;

/// One row a deployment's registration leaves in the table: its key, its fields as written, and the fields the
/// registration wrote, which are what `register_model` records as the row's registered fields
#[derive(Clone, Debug, PartialEq)]
pub struct RegisteredRow {
    pub key: String,
    pub fields: Fields,
    pub written: BTreeSet<String>,
}

/// Writes every deployment's rows over a catalog, in the order Python's router registers them, a later row under a
/// key replacing an earlier one
pub trait Registrations: Send + Sync {
    fn rows(&self, cost_map: &CostMap, deployments: &[Arc<Deployment>]) -> Vec<RegisteredRow>;
}

/// Registers nothing, so the table is the installed cost map as it is
#[cfg(test)]
pub struct NoRegistrations;

#[cfg(test)]
impl Registrations for NoRegistrations {
    fn rows(&self, _: &CostMap, _: &[Arc<Deployment>]) -> Vec<RegisteredRow> {
        Vec::new()
    }
}

/// The installed cost map with the deployments' rows on top
pub(crate) struct Registered {
    cost_map: Arc<CostMap>,
    rows: HashMap<String, Row>,
    /// Each registered key under its lowercase spelling, for a lookup that ignores case
    folded: HashMap<String, String>,
}

struct Row {
    fields: Arc<Fields>,
    written: BTreeSet<String>,
}

impl Registered {
    pub(crate) fn new(
        cost_map: Arc<CostMap>,
        registrations: &dyn Registrations,
        deployments: &[Arc<Deployment>],
    ) -> Self {
        let rows: HashMap<String, Row> = registrations
            .rows(&cost_map, deployments)
            .into_iter()
            .map(|row| {
                let written = row.written;
                (
                    row.key,
                    Row {
                        fields: Arc::new(row.fields),
                        written,
                    },
                )
            })
            .collect();
        let folded = rows
            .keys()
            .map(|key| (key.to_lowercase(), key.clone()))
            .collect();
        Self {
            cost_map,
            rows,
            folded,
        }
    }

    pub(crate) fn cost_map(&self) -> &Arc<CostMap> {
        &self.cost_map
    }

    pub(crate) fn catalog(&self) -> &Catalog {
        self.cost_map.catalog()
    }
}

impl CatalogView for Registered {
    fn contains(&self, key: &str) -> bool {
        self.rows.contains_key(key) || self.catalog().contains(key)
    }

    fn find_key(&self, name: &str) -> Option<String> {
        if self.rows.contains_key(name) {
            return Some(name.to_owned());
        }
        self.catalog()
            .find_key(name)
            .or_else(|| self.folded.get(&name.to_lowercase()).cloned())
    }

    fn fields(&self, key: &str) -> Option<Arc<Fields>> {
        match self.rows.get(key) {
            Some(row) => Some(row.fields.clone()),
            None => self.catalog().fields(key),
        }
    }

    fn registered_fields(&self, key: &str) -> BTreeSet<String> {
        self.rows
            .get(key)
            .map(|row| row.written.clone())
            .unwrap_or_default()
    }

    fn lowered(&self, key: &str, provider: &str) -> Option<Arc<LoweredRow>> {
        match self.rows.get(key) {
            Some(row) => Some(Arc::new(LoweredRow::lower(row.fields.clone(), provider))),
            None => self.catalog().lowered(key, provider),
        }
    }
}
