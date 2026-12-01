//! Where a `register_model` write of a key lands in a host's table, and the row it starts from: `registration_base`,
//! `_fallback_registration`, `_resolve_builtin_model_cost_entry`, `_without_synthesized_costs` and
//! `_without_overridden_price_variants` in `litellm/utils.py`

use indexmap::IndexMap;
use litellm_llms_types::providers::bedrock::{
    names_only_a_cross_region, strip_bedrock_routing_prefix,
};

use super::model_info_of::{
    AUTHENTICATING_PROVIDERS, CatalogModelInfo, CatalogSource, HostValue, ModelInfoOf, Refusal,
};
use super::names::strip_model_name;
use super::{model_info_of, provider_matches};

const PROVIDER: &str = "litellm_provider";
/// `_TOKEN_COST_FIELDS`
const TOKEN_COSTS: [&str; 2] = ["input_cost_per_token", "output_cost_per_token"];
/// `_BEDROCK_REGION_PREFIXES`
const BEDROCK_REGION_PREFIXES: [&str; 8] = [
    "us.",
    "eu.",
    "apac.",
    "jp.",
    "au.",
    "us-gov.",
    "global.",
    "ap-northeast-1.",
];

/// Where a registration lands: the row key it writes and the row it starts from, and whether that row came from a
/// built-in entry
#[derive(Clone, Debug, PartialEq)]
pub struct Landing<V> {
    pub key: String,
    pub base: IndexMap<String, V>,
    pub matched_builtin: bool,
}

/// The built-in row a key the lookup cannot resolve falls back to
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltinMatch<V> {
    pub key: String,
    pub entry: IndexMap<String, V>,
    /// The row is the one the key names, so the key keeps that row's own rates
    pub names_the_row: bool,
}

/// `registration_base`: the row the catalog lookup resolves `key` to, else a seed from the built-in row its shape
/// falls back to. A provider whose lookup would run an OAuth flow lands on its own key
pub fn registration_base<V: HostValue, S: CatalogSource<V>>(
    key: &str,
    registration: &IndexMap<String, V>,
    custom_llm_provider: Option<&str>,
    source: &S,
) -> Result<Landing<V>, S::Error> {
    let provider = match registration
        .get(PROVIDER)
        .filter(|provider| provider.truthy())
    {
        Some(provider) => source.text_of(provider)?,
        None => String::new(),
    };
    if skips_lookup(key, &provider) {
        return Ok(Landing {
            key: key.to_owned(),
            base: source.row(key)?.unwrap_or_default(),
            matched_builtin: true,
        });
    }
    if let ModelInfoOf::Row(info) = model_info_of(key, custom_llm_provider, source)? {
        let base = without_synthesized_costs(&info, key, registration, source)?;
        return Ok(Landing {
            key: info.key,
            base,
            matched_builtin: true,
        });
    }
    let fallback = builtin_match(key, &provider, source)?;
    let generalized = source.capability_fields(key)?.unwrap_or_default();
    let Some(fallback) = fallback else {
        return Ok(Landing {
            key: key.to_owned(),
            base: generalized,
            matched_builtin: false,
        });
    };
    let inherited = match fallback.names_the_row {
        true => fallback.entry,
        false => without_overridden_price_variants(fallback.entry, registration, source),
    };
    let own = inherited.into_iter().filter(|(field, _)| field != PROVIDER);
    Ok(Landing {
        key: key.to_owned(),
        base: generalized.into_iter().chain(own).collect(),
        matched_builtin: true,
    })
}

/// `_skips_builtin_registration_lookup`
fn skips_lookup(key: &str, provider: &str) -> bool {
    AUTHENTICATING_PROVIDERS.contains(&provider)
        || AUTHENTICATING_PROVIDERS.iter().any(|authenticating| {
            key.strip_prefix(authenticating)
                .is_some_and(|rest| rest.starts_with('/'))
        })
}

/// `_without_synthesized_costs`: the lookup sets a token cost the row leaves out to `0`, which would turn a row
/// priced by name into a free one, so a token cost stays only where the row or the registration sets it
fn without_synthesized_costs<V: HostValue, S: CatalogSource<V>>(
    info: &CatalogModelInfo<V>,
    key: &str,
    registration: &IndexMap<String, V>,
    source: &S,
) -> Result<IndexMap<String, V>, S::Error> {
    let raw = match source.row(&info.key)? {
        Some(row) => row,
        None => source.row(key)?.unwrap_or_default(),
    };
    Ok(info
        .fields
        .iter()
        .filter(|(field, _)| {
            !TOKEN_COSTS.contains(&field.as_str())
                || raw.contains_key(*field)
                || registration.contains_key(*field)
        })
        .map(|(field, value)| (field.clone(), value.clone()))
        .collect())
}

/// `_resolve_builtin_model_cost_entry`: the first row under `key`, the key behind its provider prefixes and Bedrock
/// route, a region-free spelling or its stripped name, whose provider `provider` or the key's own prefix accepts
pub fn builtin_match<V: HostValue, S: CatalogSource<V>>(
    key: &str,
    provider: &str,
    source: &S,
) -> Result<Option<BuiltinMatch<V>>, S::Error> {
    let segments: Vec<&str> = key.split('/').collect();
    let match_provider = match (provider, segments.as_slice()) {
        ("", [first, _, ..]) if source.is_provider(first)? => *first,
        (provider, _) => provider,
    };
    let mut prefix_count = segments.len() - 1;
    for (index, segment) in segments[..segments.len() - 1].iter().enumerate() {
        if !source.is_provider(segment)? {
            prefix_count = index;
            break;
        }
    }
    let prefix_stripped: Vec<String> = (1..=prefix_count)
        .map(|index| segments[index..].join("/"))
        .collect();
    let prefix_free = prefix_stripped.last().map_or(key, String::as_str);
    let base = match match_provider {
        "bedrock" | "bedrock_converse" => strip_bedrock_routing_prefix(prefix_free),
        _ => prefix_free,
    };
    if matches!(match_provider, "bedrock" | "bedrock_converse") && names_only_a_cross_region(base) {
        return Err(source.refused(Refusal::RegionOnlyBedrockModel {
            model: key.to_owned(),
        }));
    }
    let region_stripped = BEDROCK_REGION_PREFIXES
        .iter()
        .filter_map(|region| base.strip_prefix(region));
    let stripped = match match_provider {
        "" => base.to_owned(),
        provider => strip_model_name(base, provider),
    };
    let row_names: Vec<&str> = [key]
        .into_iter()
        .chain(prefix_stripped.iter().map(String::as_str))
        .chain([base, stripped.as_str()])
        .collect();
    let candidates: Vec<&str> = [key]
        .into_iter()
        .chain(prefix_stripped.iter().map(String::as_str))
        .chain([base])
        .chain(region_stripped)
        .chain([stripped.as_str()])
        .collect();
    for candidate in candidates {
        let Some(entry) = source.row(candidate)? else {
            continue;
        };
        let Some(entry_provider) = entry.get(PROVIDER).filter(|provider| !provider.is_none())
        else {
            continue;
        };
        if provider_matches(entry_provider.text().as_deref(), match_provider) {
            return Ok(Some(BuiltinMatch {
                key: candidate.to_owned(),
                entry,
                names_the_row: row_names.contains(&candidate),
            }));
        }
    }
    Ok(None)
}

/// `_without_overridden_price_variants`: a caller's flat token price is that direction's price above every
/// threshold, for every tier and batch, in every `tiered_pricing` tier and off-peak window, so each inherited rate
/// that would stand in for it there is dropped, the reasoning-token rate included for output, and each tier carries
/// the flat price instead
pub fn without_overridden_price_variants<V: HostValue, S: CatalogSource<V>>(
    entry: IndexMap<String, V>,
    registration: &IndexMap<String, V>,
    source: &S,
) -> IndexMap<String, V> {
    let flat: IndexMap<String, V> = TOKEN_COSTS
        .into_iter()
        .filter_map(|field| {
            let price = registration.get(field).filter(|price| !price.is_none())?;
            Some((field.to_owned(), price.clone()))
        })
        .collect();
    let overridden: Vec<&str> = flat
        .keys()
        .flat_map(|field| match field.as_str() {
            "input_cost_per_token" => &["input_cost_per_token"][..],
            _ => &["output_cost_per_token", "output_cost_per_reasoning_token"][..],
        })
        .copied()
        .collect();
    if overridden.is_empty() {
        return entry;
    }
    entry
        .into_iter()
        .filter(|(field, _)| !is_overridden_rate(field, &overridden))
        .map(|(field, value)| {
            let value = match field.as_str() {
                "tiered_pricing" => match value.as_maps() {
                    Some(tiers) => source.new_list(
                        tiers
                            .into_iter()
                            .map(|tier| {
                                source.new_map(
                                    without_overridden_rates(tier, &overridden)
                                        .chain(flat.clone())
                                        .collect(),
                                )
                            })
                            .collect(),
                    ),
                    None => value,
                },
                "off_peak_pricing" => match value.as_map() {
                    Some(window) => {
                        source.new_map(without_overridden_rates(window, &overridden).collect())
                    }
                    None => value,
                },
                _ => value,
            };
            (field, value)
        })
        .collect()
}

/// `_is_overridden_rate`: the field or one of its variants, keeping its cache rates
fn is_overridden_rate(field: &str, overridden: &[&str]) -> bool {
    overridden.contains(&field)
        || overridden.iter().any(|rate| {
            field
                .strip_prefix(rate)
                .is_some_and(|rest| rest.starts_with('_'))
        }) && !field.contains("_cache_")
}

fn without_overridden_rates<'a, V: 'a>(
    rates: IndexMap<String, V>,
    overridden: &'a [&str],
) -> impl Iterator<Item = (String, V)> + 'a {
    rates
        .into_iter()
        .filter(|(field, _)| !is_overridden_rate(field, overridden))
}
