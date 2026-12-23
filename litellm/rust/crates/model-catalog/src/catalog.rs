use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use encoding_rs::Encoding;
use indexmap::{IndexMap, IndexSet};
use serde::Deserialize;
use serde_json::Value;

use crate::bundled::BUNDLED_REGISTRY;
use crate::error::{Error, Loaded, Rejects, Repr, pointer_child, pointer_for_key};
use crate::fallback::{CapabilityRules, FallbackGeneralizations, FallbackRule};
use crate::model::Model;
use crate::store::{Rows, Store};
use crate::view::CatalogView;
use crate::wire::{DATING_KEYS, EntryWire, Fields};

const SAMPLE_SPEC: &str = "sample_spec";
const WEB_SEARCH_TOOL_PRICE: &str = "web_search_tool_cost_per_query";
/// The top-level key of the rules block, which is never a model row
pub const FALLBACK_GENERALIZATIONS: &str = "fallback_generalizations";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegrityLimits {
    min_model_count: usize,
    min_reference_ratio: f64,
}

#[derive(Clone, Debug)]
pub struct ModelEntry {
    fields: Fields,
}

#[derive(Clone, Copy, Debug)]
pub struct ModelMatch<'a> {
    pub matched_key: &'a str,
    pub canonical_key: &'a str,
    pub entry: &'a ModelEntry,
}

#[derive(Clone, Debug)]
struct Section {
    index: usize,
    key: String,
    value: Value,
}

/// One fetched key kept off the served map because its row failed validation
#[derive(Clone, Debug)]
pub struct Rejection<'a> {
    pub key: String,
    pub errors: Vec<&'a Error>,
    /// The bundled row for the key is served instead. `false` means the key is left out
    pub replaced_by_bundled: bool,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(untagged)]
pub enum Written<'a> {
    Entry(&'a Fields),
    Section(&'a Value),
}

#[derive(Clone, Debug)]
pub struct Catalog {
    store: Store<CatalogRows>,
    sections: Vec<Section>,
    fallback_generalizations: Option<FallbackGeneralizations>,
    capability_rules: CapabilityRules,
}

/// Models and aliases, an alias served as its owner's row
#[derive(Clone, Debug)]
struct CatalogRows {
    entries: IndexMap<String, ModelEntry>,
    aliases: IndexMap<String, String>,
    /// The aliases an `alias_of` row declared, whose own row can be rejected
    pointers: IndexSet<String>,
}

impl CatalogRows {
    fn owner<'a>(&'a self, key: &'a str) -> &'a str {
        self.aliases.get(key).map_or(key, String::as_str)
    }

    fn fields(&self, key: &str) -> Option<&Fields> {
        Some(self.entries.get(self.owner(key))?.fields())
    }
}

/// Model names match ignoring case, and keys are grouped by their raw `litellm_provider`
impl Rows for CatalogRows {
    type Row = Fields;
    type Stamp = ();

    fn fold(name: &str) -> String {
        name.to_lowercase()
    }

    fn stamp(&self) -> Self::Stamp {}

    fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key) || self.aliases.contains_key(key)
    }

    fn row(&self, key: &str) -> Option<Cow<'_, Fields>> {
        self.fields(key).map(Cow::Borrowed)
    }

    fn scan(&self, visit: &mut dyn FnMut(&str, Option<&str>)) {
        let keys = self.entries.keys().chain(self.aliases.keys());
        for key in keys {
            let provider = self
                .fields(key)
                .and_then(|fields| fields.get("litellm_provider")?.as_str());
            visit(key, provider);
        }
    }
}

impl IntegrityLimits {
    pub const UNCHECKED: Self = Self {
        min_model_count: 0,
        min_reference_ratio: 0.0,
    };

    /// What every host uses unless its operator sets otherwise: at least 50 models and half the bundled count
    pub const DEFAULT: Self = Self {
        min_model_count: 50,
        min_reference_ratio: 0.5,
    };

    pub fn min_model_count(&self) -> usize {
        self.min_model_count
    }

    pub fn min_reference_ratio(&self) -> f64 {
        self.min_reference_ratio
    }

    pub fn new(min_model_count: usize, min_reference_ratio: f64) -> Option<Self> {
        (0.0..=1.0).contains(&min_reference_ratio).then_some(Self {
            min_model_count,
            min_reference_ratio,
        })
    }

    /// `DEFAULT` with the limits a host's operator set over it, or the ratio outside 0 to 1 that was refused
    pub fn over_default(
        min_model_count: Option<usize>,
        min_reference_ratio: Option<f64>,
    ) -> Result<Self, f64> {
        let ratio = min_reference_ratio.unwrap_or(Self::DEFAULT.min_reference_ratio);
        Self::new(
            min_model_count.unwrap_or(Self::DEFAULT.min_model_count),
            ratio,
        )
        .ok_or(ratio)
    }
}

impl ModelEntry {
    pub fn field(&self, name: &str) -> Option<&Value> {
        self.fields.get(name)
    }

    pub fn fields(&self) -> &Fields {
        &self.fields
    }
}

impl Catalog {
    pub fn parse(body: &[u8]) -> Result<Loaded<Self>, Error> {
        Self::parse_rows(body, read_row)
    }

    /// The bundled registry, which CI validates. Rows are indexed but not lowered, so row problems are not collected
    pub fn parse_bundled() -> Result<Loaded<Self>, Error> {
        Self::parse_rows(BUNDLED_REGISTRY, read_trusted_row)
    }

    fn parse_rows(body: &[u8], read: fn(&Fields) -> RowRead) -> Result<Loaded<Self>, Error> {
        let document = match text_after_byte_order_mark(body) {
            Some(text) => serde_json::from_str::<Fields>(&text),
            None => serde_json::from_slice::<Fields>(body),
        }
        .map_err(|error| Error::new("", Repr::Json(error)))?;

        let mut problems = Vec::new();
        let mut sections = Vec::new();
        let mut entries = IndexMap::with_capacity(document.len());
        let mut alias_lists = Vec::new();
        let mut pointer_rows = Vec::new();
        for (index, (name, value)) in document.into_iter().enumerate() {
            let fields = match value {
                Value::Object(fields) if !is_section(&name) => fields,
                value => {
                    if !is_section(&name) {
                        problems.push(Error::from_key(&name, Repr::NotAnObject));
                    }
                    sections.push(Section {
                        index,
                        key: name,
                        value,
                    });
                    continue;
                }
            };
            let row = read(&fields);
            problems.extend(
                row.problems
                    .into_iter()
                    .map(|problem| problem.prepend(&name)),
            );
            if let Some(target) = row.alias_of {
                pointer_rows.push((name.clone(), target));
                sections.push(Section {
                    index,
                    key: name,
                    value: Value::Object(fields),
                });
                continue;
            }
            if let Some(aliases) = row.aliases {
                alias_lists.push((name.clone(), aliases));
            }
            entries.insert(name, ModelEntry { fields });
        }
        if entries.is_empty() {
            return Err(Error::new("", Repr::Empty));
        }

        let mut aliases: IndexMap<String, String> = IndexMap::new();
        for (model, names) in alias_lists {
            for alias in names {
                if entries.contains_key(&alias) {
                    problems.push(Error::from_key(&model, Repr::AliasShadowsModel { alias }));
                } else if let Some(taken_by) = aliases.get(&alias) {
                    problems.push(Error::from_key(
                        &model,
                        Repr::AliasTaken {
                            alias,
                            taken_by: taken_by.clone(),
                        },
                    ));
                } else {
                    aliases.insert(alias, model.clone());
                }
            }
        }
        let mut pointers = IndexSet::new();
        for (alias, target) in pointer_rows {
            if !entries.contains_key(&target) {
                problems.push(Error::from_key(&alias, Repr::AliasTargetMissing { target }));
            } else if let Some(taken_by) = aliases.get(&alias) {
                problems.push(Error::from_key(
                    &alias,
                    Repr::AliasTaken {
                        alias: alias.clone(),
                        taken_by: taken_by.clone(),
                    },
                ));
            } else {
                pointers.insert(alias.clone());
                aliases.insert(alias, target);
            }
        }

        let fallback_generalizations = sections
            .iter()
            .find(|section| section.key == FALLBACK_GENERALIZATIONS)
            .and_then(|section| {
                FallbackGeneralizations::deserialize(&section.value)
                    .map_err(|error| {
                        problems.push(Error::from_key(&section.key, Repr::Invalid(error)))
                    })
                    .ok()
            });
        let capability_rules = fallback_generalizations
            .as_ref()
            .map(|generalizations| CapabilityRules::new(&generalizations.rules))
            .unwrap_or_default();
        Ok(Loaded {
            value: Self {
                store: Store::new(CatalogRows {
                    entries,
                    aliases,
                    pointers,
                }),
                sections,
                fallback_generalizations,
                capability_rules,
            },
            errors: problems,
        })
    }

    pub fn problems(body: &[u8]) -> Vec<Error> {
        let Loaded {
            value: catalog,
            errors,
        } = match Self::parse(body) {
            Ok(loaded) => loaded,
            Err(fatal) => return vec![fatal],
        };
        let unread = catalog.rows().entries.iter().flat_map(|(model, entry)| {
            EntryWire::read(entry.fields())
                .unknown
                .into_iter()
                .map(move |(key, _)| {
                    Error::new(
                        pointer_child(&pointer_for_key(model), &key),
                        Repr::UnreadField,
                    )
                })
        });
        let unbilled = catalog
            .rows()
            .entries
            .iter()
            .flat_map(|(model, entry)| unbilled_web_search_tool_prices(model, entry.fields()));
        let no_fallback_rules = catalog
            .fallback_rules()
            .is_none_or(<[_]>::is_empty)
            .then(|| Error::from_key(FALLBACK_GENERALIZATIONS, Repr::NoFallbackRules));
        errors
            .into_iter()
            .chain(unread)
            .chain(unbilled)
            .chain(no_fallback_rules)
            .collect()
    }

    pub fn row_errors(model: &str, fields: &Fields) -> Vec<Error> {
        read_row(fields)
            .problems
            .into_iter()
            .map(|error| error.prepend(model))
            .collect()
    }

    pub fn entries_as_written(&self) -> impl Iterator<Item = (&str, Written<'_>)> {
        let mut sections = self.sections.iter().peekable();
        let mut entries = self.rows().entries.iter();
        (0..self.rows().entries.len() + self.sections.len()).map_while(move |index| match sections
            .next_if(|section| section.index == index)
        {
            Some(section) => Some((
                section.key.as_str(),
                match &section.value {
                    Value::Object(fields) if !is_section(&section.key) => Written::Entry(fields),
                    value => Written::Section(value),
                },
            )),
            None => entries
                .next()
                .map(|(name, entry)| (name.as_str(), Written::Entry(&entry.fields))),
        })
    }

    pub fn served_entries(&self) -> impl Iterator<Item = (&str, &Fields)> {
        let rows = self.rows();
        rows.entries
            .iter()
            .map(|(name, entry)| (name.as_str(), entry.fields()))
            .chain(
                rows.aliases
                    .iter()
                    .map(|(alias, owner)| (alias.as_str(), rows.entries[owner].fields())),
            )
    }

    pub fn check_size(&self, reference: usize, limits: IntegrityLimits) -> Result<(), Error> {
        let actual = self.model_count();
        if actual < limits.min_model_count {
            return Err(Error::new(
                "",
                Repr::BelowMinimum {
                    actual,
                    minimum: limits.min_model_count,
                },
            ));
        }
        if (actual as f64) < (reference as f64) * limits.min_reference_ratio {
            return Err(Error::new(
                "",
                Repr::Shrunk {
                    actual,
                    reference,
                    ratio: limits.min_reference_ratio,
                },
            ));
        }
        Ok(())
    }

    pub fn without_rejected(self, errors: &[Error]) -> (Self, Vec<&Error>) {
        let row_names: HashSet<String> = self
            .rows()
            .entries
            .keys()
            .cloned()
            .chain(
                self.sections
                    .iter()
                    .filter(|section| !is_section(&section.key))
                    .map(|section| section.key.clone()),
            )
            .collect();
        let rejected: HashSet<String> = errors
            .iter()
            .filter(|error| error.rejects() == Rejects::Row)
            .filter_map(|error| crate::error::pointer_root(error.path()))
            .filter(|root| row_names.contains(root))
            .collect();
        let removed_errors = errors
            .iter()
            .filter(|error| {
                crate::error::pointer_root(error.path())
                    .is_some_and(|root| rejected.contains(&root))
            })
            .collect();
        let removed_positions: HashSet<usize> = self
            .entries_as_written()
            .enumerate()
            .filter(|(_, (key, _))| rejected.contains(*key))
            .map(|(index, _)| index)
            .collect();
        let mut catalog = self;
        catalog.store.edit(|rows| {
            let CatalogRows {
                entries,
                aliases,
                pointers,
            } = rows;
            entries.retain(|name, _| !rejected.contains(name));
            aliases.retain(|alias, owner| {
                !rejected.contains(owner) && !(pointers.contains(alias) && rejected.contains(alias))
            });
            pointers.retain(|alias| aliases.contains_key(alias));
        });
        catalog
            .sections
            .retain(|section| is_section(&section.key) || !rejected.contains(&section.key));
        for section in &mut catalog.sections {
            let removed_before = removed_positions
                .iter()
                .filter(|index| **index < section.index)
                .count();
            section.index -= removed_before;
        }
        (catalog, removed_errors)
    }

    pub fn lookup(&self, key: &str) -> Option<ModelMatch<'_>> {
        let rows = self.rows();
        let found = self.store.find_key(key)?;
        let (canonical_key, entry) = rows.entries.get_key_value(rows.owner(&found))?;
        let matched_key = rows
            .entries
            .get_key_value(found.as_str())
            .map(|(key, _)| key.as_str())
            .or_else(|| {
                rows.aliases
                    .get_key_value(found.as_str())
                    .map(|(key, _)| key.as_str())
            })?;
        Some(ModelMatch {
            matched_key,
            canonical_key,
            entry,
        })
    }

    /// The row under an exact model or alias key, an alias reading its owner's row
    pub fn get(&self, key: &str) -> Option<&Fields> {
        self.rows().fields(key)
    }

    /// A top-level value that is not a model row, such as `sample_spec`
    pub fn section(&self, key: &str) -> Option<&Value> {
        self.sections
            .iter()
            .filter(|section| is_section(&section.key))
            .find(|section| section.key == key)
            .map(|section| &section.value)
    }

    pub fn model_count(&self) -> usize {
        self.rows().entries.len()
    }

    pub fn model_names(&self) -> impl Iterator<Item = &str> {
        self.rows().entries.keys().map(String::as_str)
    }

    pub fn aliases(&self) -> &IndexMap<String, String> {
        &self.rows().aliases
    }

    fn rows(&self) -> &CatalogRows {
        self.store.rows()
    }

    pub fn sample_spec(&self) -> Option<&Value> {
        self.sections
            .iter()
            .find(|section| section.key == SAMPLE_SPEC)
            .map(|section| &section.value)
    }

    pub fn fallback_rules(&self) -> Option<&[FallbackRule]> {
        Some(self.fallback_generalizations.as_ref()?.rules.as_slice())
    }

    pub fn capability_rules(&self) -> &CapabilityRules {
        &self.capability_rules
    }
}

/// The Rust host's document, which has no registrations. A row is lowered each time it is priced
impl CatalogView for Catalog {
    fn contains(&self, key: &str) -> bool {
        self.rows().contains(key)
    }

    fn find_key(&self, name: &str) -> Option<String> {
        self.store.find_key(name)
    }

    fn fields(&self, key: &str) -> Option<Arc<Fields>> {
        self.get(key).cloned().map(Arc::new)
    }

    fn registered_fields(&self, _key: &str) -> BTreeSet<String> {
        BTreeSet::new()
    }
}

struct RowRead {
    aliases: Option<Vec<String>>,
    alias_of: Option<String>,
    problems: Vec<Error>,
}

fn read_row(fields: &Fields) -> RowRead {
    let mut wire = EntryWire::read(fields);
    let scheduled_problems = std::mem::take(&mut wire.scheduled_problems);
    if let Some(target) = wire.attributes.alias_of.clone() {
        let other_fields = fields
            .keys()
            .filter(|key| *key != "alias_of")
            .map(|key| Error::from_key(key, Repr::AliasRowField));
        return RowRead {
            aliases: None,
            alias_of: Some(target),
            problems: wire
                .problems
                .into_iter()
                .chain(scheduled_problems)
                .chain(other_fields)
                .collect(),
        };
    }
    let aliases = wire.attributes.aliases.clone();
    let timezone_error = validate_timezone(&wire).err();
    let clashes = if scheduled_problems.is_empty() {
        scheduled_clashes(fields)
    } else {
        Vec::new()
    };
    let problems = Model::try_from(wire)
        .err()
        .unwrap_or_default()
        .into_iter()
        .chain(scheduled_problems)
        .chain(timezone_error)
        .chain(clashes)
        .collect();
    RowRead {
        aliases,
        alias_of: None,
        problems,
    }
}

/// The Python host applies due entries in time order over the row, a later one over an earlier one, and a null
/// removes the price, so the entries due at each instant are checked together on the row as they leave it
fn scheduled_clashes(fields: &Fields) -> Vec<Error> {
    let Some(schedule) = fields.get("scheduled_pricing").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut in_time_order: Vec<_> = schedule
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| {
            let entry = entry.as_object()?;
            let effective_at = entry.get("effective_at")?.as_str()?;
            Some((effective_at.parse::<jiff::Timestamp>().ok()?, index, entry))
        })
        .collect();
    in_time_order.sort_by_key(|(effective_at, index, _)| (*effective_at, *index));
    let row: Fields = fields
        .iter()
        .filter(|(key, _)| *key != "scheduled_pricing")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let seen = described(&priced_row_problems(&row));
    let (_, _, clashes) = in_time_order
        .chunk_by(|(earlier, _, _), (later, _, _)| earlier == later)
        .fold((row, seen, Vec::new()), |(row, seen, clashes), at_once| {
            let row = at_once
                .iter()
                .fold(row, |row, (_, _, change)| applied(row, change));
            let problems = priced_row_problems(&row);
            let now = described(&problems);
            let (_, first, _) = at_once[0];
            let path = pointer_child(&pointer_for_key("scheduled_pricing"), &first.to_string());
            let new = problems
                .into_iter()
                .filter(|problem| !seen.contains(&describe(problem)))
                .map(|problem| Error::new(path.clone(), Repr::ClashesWithRow(problem)));
            (row, now, clashes.into_iter().chain(new).collect())
        });
    clashes
}

fn applied(row: Fields, change: &Fields) -> Fields {
    change
        .iter()
        .filter(|(key, _)| !DATING_KEYS.contains(&key.as_str()))
        .fold(row, |mut row, (key, value)| {
            if value.is_null() {
                row.shift_remove(key);
            } else {
                row.insert(key.clone(), value.clone());
            }
            row
        })
}

fn priced_row_problems(fields: &Fields) -> Vec<Error> {
    let wire = EntryWire::read(fields);
    let timezone_error = validate_timezone(&wire).err();
    Model::try_from(wire)
        .err()
        .unwrap_or_default()
        .into_iter()
        .chain(timezone_error)
        .collect()
}

fn described(problems: &[Error]) -> HashSet<String> {
    problems.iter().map(describe).collect()
}

fn describe(problem: &Error) -> String {
    litellm_error::Report::new(problem).to_string()
}

fn read_trusted_row(fields: &Fields) -> RowRead {
    let read = |key: &str| fields.get(key).filter(|value| !value.is_null());
    RowRead {
        aliases: read("aliases").and_then(|value| Vec::<String>::deserialize(value).ok()),
        alias_of: read("alias_of").and_then(|value| String::deserialize(value).ok()),
        problems: Vec::new(),
    }
}

fn billed_in_rust(provider: &str, model: &str) -> bool {
    match provider {
        "anthropic" | "azure_ai" | "bedrock" | "bedrock_converse" => true,
        "bedrock_mantle" => model.to_ascii_lowercase().contains("claude"),
        _ => provider.starts_with("vertex_ai"),
    }
}

fn unbilled_web_search_tool_prices(model: &str, fields: &Fields) -> Vec<Error> {
    let Some(provider) = fields
        .get("litellm_provider")
        .and_then(Value::as_str)
        .filter(|provider| billed_in_rust(provider, model))
    else {
        return Vec::new();
    };
    let row = pointer_for_key(model);
    let is_set = |price: Option<&Value>| price.is_some_and(|price| !price.is_null());
    let on_row = is_set(fields.get(WEB_SEARCH_TOOL_PRICE))
        .then(|| pointer_child(&row, WEB_SEARCH_TOOL_PRICE));
    let scheduled = fields
        .get("scheduled_pricing")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
        .filter(|(_, change)| is_set(change.get(WEB_SEARCH_TOOL_PRICE)))
        .map(|(index, _)| {
            pointer_child(
                &pointer_child(
                    &pointer_child(&row, "scheduled_pricing"),
                    &index.to_string(),
                ),
                WEB_SEARCH_TOOL_PRICE,
            )
        });
    on_row
        .into_iter()
        .chain(scheduled)
        .map(|path| {
            Error::new(
                path,
                Repr::UnbilledPrice {
                    provider: provider.to_owned(),
                },
            )
        })
        .collect()
}

fn text_after_byte_order_mark(body: &[u8]) -> Option<Cow<'_, str>> {
    let (encoding, mark) = Encoding::for_bom(body)?;
    encoding.decode_without_bom_handling_and_without_replacement(&body[mark..])
}

fn is_section(key: &str) -> bool {
    key == SAMPLE_SPEC || key == FALLBACK_GENERALIZATIONS
}

fn validate_timezone(wire: &EntryWire) -> Result<(), Error> {
    let Some(zone) = wire
        .off_peak
        .as_ref()
        .and_then(|off_peak| off_peak.weekday_timezone.as_deref())
        .map(str::trim)
    else {
        return Ok(());
    };
    if !zone.is_empty() && jiff::tz::TimeZone::get(zone).is_err() {
        return Err(Error::from_path(
            "off_peak_pricing.weekday_timezone",
            Repr::UnknownTimezone {
                zone: zone.to_owned(),
            },
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const RULES: &str = r#""fallback_generalizations":{"rules":[{"name":"family","pattern":"^new-","model_info":{"mode":"chat"}}]}"#;

    #[rstest]
    #[case::clean(format!(r#"{{{RULES},"m":{{"litellm_provider":"test"}}}}"#), vec![])]
    #[case::not_json("{".to_owned(), vec![("", "json")])]
    #[case::row_error(format!(r#"{{{RULES},"m":{{}}}}"#), vec![("/m/litellm_provider", "missing_provider")])]
    #[case::unread_key(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","typo_cost":1}}}}"#),
        vec![("/m/typo_cost", "unread_field")]
    )]
    #[case::empty_model_key(
        format!(r#"{{{RULES},"":{{"litellm_provider":"test","future_field":true}}}}"#),
        vec![("//future_field", "unread_field")]
    )]
    #[case::unread_key_on_invalid_row(
        format!(r#"{{{RULES},"m":{{"typo_cost":1}}}}"#),
        vec![("/m/litellm_provider", "missing_provider"), ("/m/typo_cost", "unread_field")]
    )]
    #[case::escaped_unread_key_on_invalid_row(
        format!(r#"{{{RULES},"open/router~v1":{{"typo/cost~":1}}}}"#),
        vec![("/open~1router~0v1/litellm_provider", "missing_provider"), ("/open~1router~0v1/typo~1cost~0", "unread_field")]
    )]
    #[case::web_search_tool_price_on_an_anthropic_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"anthropic","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![("/m/web_search_tool_cost_per_query", "unbilled_price")]
    )]
    #[case::web_search_tool_price_on_an_azure_ai_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"azure_ai","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![("/m/web_search_tool_cost_per_query", "unbilled_price")]
    )]
    #[case::web_search_tool_price_on_a_bedrock_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"bedrock","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![("/m/web_search_tool_cost_per_query", "unbilled_price")]
    )]
    #[case::web_search_tool_price_on_a_bedrock_converse_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"bedrock_converse","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![("/m/web_search_tool_cost_per_query", "unbilled_price")]
    )]
    #[case::web_search_tool_price_on_a_vertex_partner_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"vertex_ai-anthropic_models","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![("/m/web_search_tool_cost_per_query", "unbilled_price")]
    )]
    #[case::web_search_tool_price_scheduled_on_an_anthropic_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"anthropic","scheduled_pricing":[{{"effective_at":"2026-12-01T00:00:00Z","input_cost_per_token":1e-6}},{{"effective_at":"2027-01-01T00:00:00Z","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}]}}}}"#),
        vec![("/m/scheduled_pricing/1/web_search_tool_cost_per_query", "unbilled_price")]
    )]
    #[case::web_search_tool_price_removed_on_an_anthropic_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"anthropic","web_search_tool_cost_per_query":null,"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","web_search_tool_cost_per_query":null}}]}}}}"#),
        vec![]
    )]
    #[case::scheduled_misspelled_price(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","scheduled_pricing":[{{"effective_at":"2026-12-01T00:00:00Z","input_cost_per_tokne":1e-6}}]}}}}"#),
        vec![("/m/scheduled_pricing/0/input_cost_per_tokne", "unknown_block_key")]
    )]
    #[case::scheduled_negative_price(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","scheduled_pricing":[{{"effective_at":"2026-12-01T00:00:00Z","input_cost_per_token":-1}}]}}}}"#),
        vec![("/m/scheduled_pricing/0/input_cost_per_token", "invalid")]
    )]
    #[case::scheduled_calendar_date(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","scheduled_pricing":[{{"effective_at":"2026-12-01","input_cost_per_token":1e-6}}]}}}}"#),
        vec![("/m/scheduled_pricing/0", "invalid")]
    )]
    #[case::scheduled_tier_gap(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","scheduled_pricing":[{{"effective_at":"2026-12-01T00:00:00Z","tiered_pricing":[{{"range":[0,1000],"input_cost_per_token":1e-6}},{{"range":[5000,10000],"input_cost_per_token":2e-6}}]}}]}}}}"#),
        vec![("/m/scheduled_pricing/0/tiered_pricing/1", "tier_gap")]
    )]
    #[case::scheduled_off_peak_rates(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","scheduled_pricing":[{{"effective_at":"2026-12-01T00:00:00Z","off_peak_pricing":{{"hours_utc":"16:30-00:30","input_cost_per_token":1e-6}}}}]}}}}"#),
        vec![]
    )]
    #[case::scheduled_date_alone(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","scheduled_pricing":[{{"effective_at":"2026-12-01T00:00:00Z","source":"https://example.com"}}]}}}}"#),
        vec![("/m/scheduled_pricing/0", "no_scheduled_prices")]
    )]
    #[case::scheduled_tiers_on_a_row_with_token_bands(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}}]}}}}"#),
        vec![("/m/scheduled_pricing/0", "clashes_with_row")]
    )]
    #[case::scheduled_token_band_on_a_tiered_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}],"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","output_cost_per_token_above_200k_tokens":3e-6}}]}}}}"#),
        vec![("/m/scheduled_pricing/0", "clashes_with_row")]
    )]
    #[case::scheduled_tiers_that_remove_the_token_bands(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","input_cost_per_token_above_200k_tokens":null,"tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}}]}}}}"#),
        vec![]
    )]
    #[case::scheduled_entries_apply_in_time_order(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-02-01T00:00:00Z","input_cost_per_token_above_200k_tokens":null,"tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}},{{"effective_at":"2027-01-01T00:00:00+00:00","input_cost_per_token_above_200k_tokens":3e-6}}]}}}}"#),
        vec![]
    )]
    #[case::scheduled_clash_a_later_entry_removes(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}},{{"effective_at":"2027-02-01T00:00:00Z","input_cost_per_token_above_200k_tokens":null}}]}}}}"#),
        vec![("/m/scheduled_pricing/0", "clashes_with_row")]
    )]
    #[case::scheduled_tiers_and_band_removal_due_at_once(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}},{{"effective_at":"2027-01-01T00:00:00Z","input_cost_per_token_above_200k_tokens":null}}]}}}}"#),
        vec![]
    )]
    #[case::scheduled_tiers_and_band_removal_due_at_once_in_two_offsets(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-01-01T08:00:00Z","tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}},{{"effective_at":"2027-01-01T00:00:00-08:00","input_cost_per_token_above_200k_tokens":null}}]}}}}"#),
        vec![]
    )]
    #[case::scheduled_tiers_and_an_unrelated_price_due_at_once(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}},{{"effective_at":"2027-01-01T00:00:00Z","output_cost_per_token":3e-6}}]}}}}"#),
        vec![("/m/scheduled_pricing/0", "clashes_with_row")]
    )]
    #[case::web_search_tool_price_on_an_openai_row(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"openai","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![]
    )]
    #[case::web_search_tool_price_on_a_bedrock_mantle_claude_row(
        format!(r#"{{{RULES},"anthropic.Claude-m":{{"litellm_provider":"bedrock_mantle","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![("/anthropic.Claude-m/web_search_tool_cost_per_query", "unbilled_price")]
    )]
    #[case::web_search_tool_price_on_a_bedrock_mantle_row_without_claude(
        format!(r#"{{{RULES},"m":{{"litellm_provider":"bedrock_mantle","web_search_tool_cost_per_query":{{"search_context_size_medium":0.01}}}}}}"#),
        vec![]
    )]
    #[case::no_rules(
        r#"{"m":{"litellm_provider":"test"}}"#.to_owned(),
        vec![("/fallback_generalizations", "no_fallback_rules")]
    )]
    #[case::empty_rules(
        r#"{"fallback_generalizations":{"rules":[]},"m":{"litellm_provider":"test"}}"#.to_owned(),
        vec![("/fallback_generalizations", "no_fallback_rules")]
    )]
    fn problems_list_what_a_cost_map_change_must_fix(
        #[case] body: String,
        #[case] expected: Vec<(&str, &str)>,
    ) {
        let problems: Vec<_> = Catalog::problems(body.as_bytes())
            .iter()
            .map(|problem| (problem.path().to_owned(), <&str>::from(problem.kind())))
            .collect();
        let expected: Vec<_> = expected
            .into_iter()
            .map(|(path, kind)| (path.to_owned(), kind))
            .collect();
        assert_eq!(problems, expected);
    }

    #[rstest]
    fn a_bad_scheduled_price_leaves_the_row_priced_as_it_is_now() {
        let row = |schedule: Value| {
            let Value::Object(fields) = serde_json::json!({
                "litellm_provider": "test",
                "input_cost_per_token": 1e-6,
                "cache_creation_input_token_cost": 2e-6,
                "scheduled_pricing": schedule
            }) else {
                unreachable!("a row is an object")
            };
            fields
        };
        let bad =
            row(serde_json::json!([{"effective_at": "2026-12-01", "input_cost_per_tokne": -1}]));

        let priced_now = Model::from_fields(&row(Value::Array(Vec::new())))
            .expect("a row with no schedule loads")
            .prices;

        assert_eq!(
            Model::from_fields(&bad).map(|model| model.prices).ok(),
            Some(priced_now)
        );
        assert_eq!(
            Catalog::row_errors("m", &bad)
                .iter()
                .map(|problem| problem.path().to_owned())
                .collect::<Vec<_>>(),
            [
                "/m/scheduled_pricing/0",
                "/m/scheduled_pricing/0/input_cost_per_tokne"
            ]
        );
    }

    #[rstest]
    fn a_scheduled_clash_names_the_row_problem_it_causes() {
        let body = format!(
            r#"{{{RULES},"m":{{"litellm_provider":"test","input_cost_per_token":1e-6,"input_cost_per_token_above_200k_tokens":2e-6,"scheduled_pricing":[{{"effective_at":"2027-01-01T00:00:00Z","tiered_pricing":[{{"range":[0,200000],"input_cost_per_token":1e-6}},{{"range":[200000,1000000],"input_cost_per_token":2e-6}}]}}]}}}}"#
        );
        let reports: Vec<_> = Catalog::problems(body.as_bytes())
            .iter()
            .map(|problem| litellm_error::Report::new(problem).to_string())
            .collect();
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert!(
            reports[0].contains("input_cost_per_token_above_200k_tokens")
                && reports[0].contains(&Repr::BandsFromTwoSources.to_string()),
            "{}",
            reports[0]
        );
    }

    #[rstest]
    fn runtime_parsing_preserves_custom_fields_and_recovers_valid_rows() {
        let body = br#"{
            "good":{"litellm_provider":"test","custom_metadata":true},
            "bad":{"litellm_provider":"test","input_cost_per_token":"wrong"}
        }"#;
        let loaded = Catalog::parse(body).unwrap();
        assert_eq!(loaded.errors.len(), 1);
        assert_eq!(loaded.errors[0].path(), "/bad/input_cost_per_token");
        let (catalog, rejected) = loaded.value.without_rejected(&loaded.errors);
        assert_eq!(rejected.len(), 1);
        assert!(catalog.lookup("bad").is_none());
        let good = catalog.lookup("good").unwrap();
        assert!(Model::from_fields(good.entry.fields()).is_ok());
        assert_eq!(
            good.entry.field("custom_metadata"),
            Some(&Value::Bool(true))
        );
        assert!(
            Catalog::problems(body)
                .iter()
                .any(|problem| problem.kind() == crate::ErrorKind::UnreadField)
        );
        assert!(
            Catalog::problems(body)
                .iter()
                .any(|problem| problem.kind() == crate::ErrorKind::NoFallbackRules)
        );
    }

    #[rstest]
    #[case::nothing_set(None, None, Ok(IntegrityLimits::DEFAULT))]
    #[case::only_the_count(Some(7), None, Ok(IntegrityLimits::new(7, 0.5).unwrap()))]
    #[case::only_the_ratio(None, Some(0.25), Ok(IntegrityLimits::new(50, 0.25).unwrap()))]
    #[case::both(Some(7), Some(0.25), Ok(IntegrityLimits::new(7, 0.25).unwrap()))]
    #[case::a_ratio_above_one(Some(7), Some(1.5), Err(1.5))]
    #[case::a_negative_ratio(None, Some(-0.1), Err(-0.1))]
    fn limits_an_operator_set_go_over_the_defaults(
        #[case] min_model_count: Option<usize>,
        #[case] min_reference_ratio: Option<f64>,
        #[case] limits: Result<IntegrityLimits, f64>,
    ) {
        assert_eq!(
            IntegrityLimits::over_default(min_model_count, min_reference_ratio),
            limits
        );
    }

    #[rstest]
    fn the_default_limits_are_fifty_models_and_half_the_bundled_count() {
        assert_eq!(
            IntegrityLimits::DEFAULT,
            IntegrityLimits::new(50, 0.5).unwrap()
        );
    }
}
