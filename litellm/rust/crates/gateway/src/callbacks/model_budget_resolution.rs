//! Model names and precedence for a per-model budget.

use std::{borrow::Cow, cmp::Reverse, collections::BTreeMap};

use litellm_gateway_auth_core::record::ModelBudget;
use litellm_llms_types::providers::bedrock::bedrock_base_model;
use litellm_model_catalog::Catalog;
use litellm_redis_store::model_budgets::Period;
use litellm_router_core::{registry::Registry, resolve::model_access_groups};

pub(super) type Entries = BTreeMap<String, ModelBudget>;

/// One resolved budget. The configured name owns the counter even when a different name matched.
pub(super) struct Resolved<'a> {
    pub model: &'a str,
    pub duration: &'a str,
    pub period: Period,
    pub max: Option<f64>,
}

fn usable<'a>(model: &'a str, budget: &'a ModelBudget) -> Option<Resolved<'a>> {
    let ModelBudget::Config(config) = budget else {
        return None;
    };
    let duration = config.budget_duration.as_deref()?;
    Some(Resolved {
        model,
        duration,
        period: Period::parse(duration)?,
        max: config.max_budget.filter(|max| *max >= 0.0),
    })
}

fn names<'a>(catalog: &Catalog, model: &'a str) -> impl Iterator<Item = &'a str> {
    let base = bedrock_base_model(model);
    let bedrock = catalog
        .get(base)
        .and_then(|row| row.get("litellm_provider"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|provider| provider.starts_with("bedrock"));
    [
        Some(model),
        model.rsplit('/').next(),
        bedrock.then_some(base),
        bedrock
            .then(|| base.split_once('.').map(|(_, name)| name))
            .flatten(),
    ]
    .into_iter()
    .flatten()
}

fn candidates<'a>(catalog: &Catalog, registry: &'a Registry, model: &'a str) -> Vec<&'a str> {
    [Some(model), registry.alias_of(model)]
        .into_iter()
        .flatten()
        .flat_map(|name| names(catalog, name))
        .collect()
}

fn latest(catalog: &Catalog, model: &str) -> Option<String> {
    let aliases = catalog.aliases();
    let Some((provider, name)) = model.split_once('/') else {
        return aliases.get(model).cloned();
    };
    let prefix = format!("{provider}/");
    let owner = aliases.get(model).or_else(|| {
        let owner = aliases.get(name)?;
        let row = catalog.get(owner)?;
        (row.get("litellm_provider")?.as_str()? == provider).then_some(owner)
    })?;
    let target = owner.strip_prefix(&prefix).unwrap_or(owner);
    (target != name).then(|| format!("{prefix}{target}"))
}

pub(super) fn resolved_entries<'a, 'm>(
    entries: &'a Entries,
    key: Option<&Entries>,
    catalog: &Catalog,
    registry: &Registry,
    model: &'m str,
    team: Option<&str>,
) -> Vec<(Resolved<'a>, Vec<Cow<'m, str>>)> {
    let mut resolved: Vec<(Resolved<'_>, Vec<Cow<'_, str>>)> = Vec::new();
    let expanded = latest(catalog, model).filter(|expanded| expanded != model);
    for requested in std::iter::once(Cow::Borrowed(model)).chain(expanded.map(Cow::Owned)) {
        let Some(budget) = resolve(entries, key, catalog, registry, &requested, team) else {
            continue;
        };
        if let Some((_, names)) = resolved.iter_mut().find(|(existing, _)| {
            existing.model == budget.model && existing.duration == budget.duration
        }) {
            names.push(requested);
        } else {
            resolved.push((budget, vec![requested]));
        }
    }
    resolved
}

fn matches(pattern: &str, name: &str) -> bool {
    let Some((head, rest)) = pattern.split_once('*') else {
        return pattern == name;
    };
    let (middle, tail) = rest.rsplit_once('*').unwrap_or(("", rest));
    let Some(mut remaining) = name
        .strip_prefix(head)
        .and_then(|name| name.strip_suffix(tail))
    else {
        return false;
    };
    for piece in middle.split('*').filter(|piece| !piece.is_empty()) {
        let Some((_, tail)) = remaining.split_once(piece) else {
            return false;
        };
        remaining = tail;
    }
    true
}

fn resolve<'a>(
    entries: &'a Entries,
    key: Option<&Entries>,
    catalog: &Catalog,
    registry: &Registry,
    model: &str,
    team: Option<&str>,
) -> Option<Resolved<'a>> {
    let names = candidates(catalog, registry, model);
    let exact = |name: &str| {
        entries
            .get_key_value(name)
            .and_then(|(name, budget)| usable(name, budget))
    };
    let replaces = key.is_some_and(|key| {
        names
            .iter()
            .find_map(|name| usable(name, key.get(*name)?))
            .is_some_and(|budget| budget.max.is_some())
    });
    if !replaces && let Some(budget) = names.iter().find_map(|name| exact(name)) {
        return Some(budget);
    }
    let groups = model_access_groups(registry, model, team);
    if let Some(budget) = entries
        .keys()
        .filter(|name| {
            !name.contains('*')
                && !names.contains(&name.as_str())
                && groups.contains(*name)
                && registry.group(name).is_none()
        })
        .find_map(|name| exact(name))
    {
        return Some(budget);
    }
    entries
        .iter()
        .filter(|(pattern, _)| {
            pattern.contains('*') && names.iter().any(|name| matches(pattern, name))
        })
        .filter_map(|(name, budget)| {
            let wildcards = name.bytes().filter(|byte| *byte == b'*').count();
            Some((
                (name.chars().count() - wildcards, Reverse(wildcards), name),
                usable(name, budget)?,
            ))
        })
        .max_by_key(|(precedence, _)| *precedence)
        .map(|(_, budget)| budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use litellm_model_catalog::CostMap;
    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    #[case::direct("metered")]
    #[case::alias("alias")]
    fn resolves_a_budget_for_the_deployments_access_group(#[case] model: &str) {
        let registry = Registry::build(
            serde_json::from_value(json!([{
                "model_name": "metered",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"access_groups": ["family"]},
            }]))
            .unwrap(),
            BTreeMap::from([("alias".to_owned(), "metered".to_owned())]),
            Vec::new(),
        )
        .unwrap();
        let entries = serde_json::from_value(json!({
            "family": {"budget_limit": 1.0, "time_period": "1h"},
        }))
        .unwrap();
        let prices = CostMap::from_bundled();
        let budget = resolve(&entries, None, prices.catalog(), &registry, model, None).unwrap();

        assert_eq!((budget.model, budget.max), ("family", Some(1.0)));
    }

    #[rstest]
    #[case::canonical_only(false, false)]
    #[case::both_names(true, false)]
    #[case::one_glob(false, true)]
    fn catalog_alias_resolves_each_counter_once(#[case] alias_budget: bool, #[case] glob: bool) {
        let registry = Registry::build(Vec::new(), BTreeMap::new(), Vec::new()).unwrap();
        let prices = CostMap::from_bundled();
        let model = "claude-haiku-latest";
        let canonical = prices.catalog().aliases().get(model).unwrap();
        let mut entries = Entries::new();
        let policy =
            serde_json::from_value(json!({"budget_limit": 1.0, "time_period": "1h"})).unwrap();
        entries.insert(
            if glob {
                "claude-haiku*".to_owned()
            } else {
                canonical.clone()
            },
            policy,
        );
        if alias_budget {
            entries.insert(
                model.to_owned(),
                serde_json::from_value(json!({"budget_limit": 2.0, "time_period": "1h"})).unwrap(),
            );
        }
        let resolved = resolved_entries(&entries, None, prices.catalog(), &registry, model, None);
        let actual: Vec<_> = resolved
            .iter()
            .map(|(entry, names)| (entry.model, names.as_slice()))
            .collect();
        let canonical_name = Cow::Borrowed(canonical.as_str());
        let alias_name = Cow::Borrowed(model);
        if glob {
            assert_eq!(
                actual,
                vec![("claude-haiku*", [alias_name, canonical_name].as_slice())]
            );
        } else if alias_budget {
            assert_eq!(
                actual,
                vec![
                    (model, [alias_name].as_slice()),
                    (canonical.as_str(), [canonical_name].as_slice())
                ]
            );
        } else {
            assert_eq!(
                actual,
                vec![(canonical.as_str(), [canonical_name].as_slice())]
            );
        }
    }

    #[rstest]
    #[case::a_glob_matches_multiple_pieces("a*b*c", "aa-bb-c", true)]
    #[case::a_glob_requires_the_end("a*b*c", "aa-bb-cd", false)]
    #[case::pieces_must_not_overlap("aa*aa", "aaa", false)]
    #[case::consecutive_wildcards("a**b", "ab", true)]
    fn glob_requires_literals_in_order(
        #[case] pattern: &str,
        #[case] model: &str,
        #[case] wanted: bool,
    ) {
        assert_eq!(matches(pattern, model), wanted);
    }
}
