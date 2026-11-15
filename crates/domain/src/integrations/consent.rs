//! What an organization consents to when a platform-level plugin, integration or guardrail
//! receives its data (§8.6, §8.20.9, plan OD-11).

use std::collections::BTreeSet;
use std::str::FromStr;

use serde_json::Value;

/// The kind of platform-level resource a consent covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConsentTarget {
    Plugin,
    Integration,
    Guardrail,
}

persisted_names!(ConsentTarget, as_str, {
    Plugin => "plugin",
    Integration => "integration",
    Guardrail => "guardrail",
});

/// A class of data a destination may receive; a consent names the classes it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DataCategory {
    Content,
    Images,
    Tools,
    Identity,
    Headers,
}

persisted_names!(DataCategory, as_str, {
    Content => "content",
    Images => "images",
    Tools => "tools",
    Identity => "identity",
    Headers => "headers",
});

/// An instance's `data_categories` that is not a list of known category names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("data_categories must be a list of known data category names")]
pub struct InvalidDataCategories;

/// What a destination instance may send out: the classes its driver always carries (`baseline`)
/// plus the ones its `params.data_categories` declares. A consent has to cover this whole set.
pub fn declared_categories(
    baseline: &[DataCategory],
    params: &Value,
) -> Result<BTreeSet<DataCategory>, InvalidDataCategories> {
    let declared = match params.get("data_categories") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(names)) => names
            .iter()
            .map(|name| {
                name.as_str()
                    .and_then(|name| DataCategory::from_str(name).ok())
                    .ok_or(InvalidDataCategories)
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err(InvalidDataCategories),
    };
    Ok(baseline.iter().copied().chain(declared).collect())
}
