use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use jiff::Timestamp;
use serde_json::Value;

use crate::cost_map::CostMap;
use crate::view::CatalogView;
use crate::wire::Fields;

const SCHEDULED_PRICING: &str = "scheduled_pricing";
const EFFECTIVE_AT: &str = "effective_at";
const SOURCE: &str = "source";

#[derive(Clone, Debug)]
pub struct ScheduledCostMap {
    cost_map: Arc<CostMap>,
    changed: HashMap<String, Arc<Fields>>,
    next_change: Option<Timestamp>,
}

struct Change<'a> {
    effective_at: Timestamp,
    prices: &'a Fields,
}

impl ScheduledCostMap {
    pub fn at(cost_map: Arc<CostMap>, now: Timestamp) -> Self {
        let scheduled: Vec<(&str, &Fields, Vec<Change<'_>>)> = cost_map
            .catalog()
            .served_entries()
            .filter_map(|(name, fields)| Some((name, fields, changes(fields)?)))
            .collect();
        let next_change = scheduled
            .iter()
            .flat_map(|(_, _, changes)| changes)
            .map(|change| change.effective_at)
            .filter(|effective_at| *effective_at > now)
            .min();
        let changed = scheduled
            .into_iter()
            .map(|(name, fields, changes)| {
                let due = changes
                    .into_iter()
                    .filter(|change| change.effective_at <= now);
                (name.to_owned(), Arc::new(due.fold(fields.clone(), apply)))
            })
            .collect();
        Self {
            changed,
            next_change,
            cost_map,
        }
    }

    pub fn is_current(&self, cost_map: &Arc<CostMap>, now: Timestamp) -> bool {
        Arc::ptr_eq(&self.cost_map, cost_map)
            && self
                .next_change
                .is_none_or(|effective_at| now < effective_at)
    }
}

impl CatalogView for ScheduledCostMap {
    fn contains(&self, key: &str) -> bool {
        CatalogView::contains(self.cost_map.catalog(), key)
    }

    fn find_key(&self, name: &str) -> Option<String> {
        CatalogView::find_key(self.cost_map.catalog(), name)
    }

    fn fields(&self, key: &str) -> Option<Arc<Fields>> {
        self.changed
            .get(key)
            .cloned()
            .or_else(|| CatalogView::fields(self.cost_map.catalog(), key))
    }

    fn registered_fields(&self, key: &str) -> BTreeSet<String> {
        self.cost_map.catalog().registered_fields(key)
    }
}

fn changes(fields: &Fields) -> Option<Vec<Change<'_>>> {
    let mut changes: Vec<Change<'_>> = fields
        .get(SCHEDULED_PRICING)?
        .as_array()?
        .iter()
        .filter_map(|entry| {
            let prices = entry.as_object()?;
            Some(Change {
                effective_at: effective_at(prices.get(EFFECTIVE_AT)?)?,
                prices,
            })
        })
        .collect();
    changes.sort_by_key(|change| change.effective_at);
    Some(changes)
}

fn effective_at(written: &Value) -> Option<Timestamp> {
    let written = written.as_str()?;
    written
        .parse()
        .or_else(|_| format!("{written}Z").parse())
        .ok()
}

fn apply(mut row: Fields, change: Change<'_>) -> Fields {
    let prices = change
        .prices
        .iter()
        .filter(|(name, _)| ![EFFECTIVE_AT, SOURCE].contains(&name.as_str()));
    for (name, price) in prices {
        match price {
            Value::Null => row.remove(name),
            price => row.insert(name.clone(), price.clone()),
        };
    }
    row
}
