//! What a `register_model` write leaves on the row it lands on (`model_cost_registration_write` in
//! `litellm/utils.py`), and the registration `register_model(persist_across_reloads=True)` keeps for a key, both over
//! the host's own values

use std::collections::BTreeSet;

use indexmap::IndexMap;
use num_traits::ToPrimitive;

use crate::HostValue;

const PROVIDER: &str = "litellm_provider";
const CACHE_READ: &str = "cache_read_input_token_cost";
const EXPLICIT_CACHE_READ: &str = "explicit_cache_read_input_token_cost";
const VIDEO_PRICE: &str = "output_cost_per_video";
const VIDEO_PRICES_PER_SECOND: [&str; 2] =
    ["output_cost_per_second", "output_cost_per_video_per_second"];

/// The host values a write builds
pub trait WriteSource<V> {
    fn new_none(&self) -> V;
    fn new_int(&self, number: i64) -> V;
    fn new_float(&self, number: f64) -> V;
    fn new_map(&self, fields: IndexMap<String, V>) -> V;
}

/// A row as a write leaves it: its fields and every field a registration has written to it
#[derive(Clone, Debug, PartialEq)]
pub struct MergedRow<V> {
    pub fields: IndexMap<String, V>,
    pub registered_fields: BTreeSet<String>,
}

/// The row under a landing key before a write: its fields and the fields registrations wrote to it
#[derive(Debug)]
pub struct Current<'a, V> {
    pub fields: &'a IndexMap<String, V>,
    pub registered_fields: &'a BTreeSet<String>,
}

/// `base_fields_replaced_by`: the base row fields `registration` supersedes without naming them
pub fn base_fields_replaced_by<V: HostValue>(
    registration: &IndexMap<String, V>,
) -> Vec<&'static str> {
    let explicit_cache_read =
        set(registration, CACHE_READ) && !set(registration, EXPLICIT_CACHE_READ);
    let video_price = !set(registration, VIDEO_PRICE)
        && VIDEO_PRICES_PER_SECOND
            .iter()
            .any(|field| set(registration, field));
    [
        explicit_cache_read.then_some(EXPLICIT_CACHE_READ),
        video_price.then_some(VIDEO_PRICE),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// `model_cost_registration_write(current, base, registration)`: `registration` written over `base`, a `None`
/// provider in `base` left out, the fields it supersedes cleared, all of it written over `current`
pub fn registration_write<V: HostValue, S: WriteSource<V>>(
    current: Option<Current<'_, V>>,
    base: &IndexMap<String, V>,
    registration: &IndexMap<String, V>,
    source: &S,
) -> MergedRow<V> {
    let existing: IndexMap<String, V> = base
        .iter()
        .filter(|(field, value)| *field != PROVIDER || !value.is_none())
        .map(|(field, value)| (field.clone(), value.clone()))
        .collect();
    let cleared = base_fields_replaced_by(registration)
        .into_iter()
        .map(|field| (field.to_owned(), source.new_none()));
    let entry = updated(existing, registration, source)
        .into_iter()
        .chain(cleared);
    let fields = current
        .as_ref()
        .map(|current| current.fields.clone())
        .unwrap_or_default()
        .into_iter()
        .chain(entry)
        .collect();
    let registered_fields = current
        .as_ref()
        .map(|current| current.registered_fields.clone())
        .unwrap_or_default()
        .into_iter()
        .chain(
            registration
                .iter()
                .filter(|(_, value)| !value.is_none())
                .map(|(field, _)| field.clone()),
        )
        .collect();
    MergedRow {
        fields,
        registered_fields,
    }
}

/// The registration kept for a key: `registration` written over the one kept before it, without the fields it
/// supersedes
pub fn kept_registration<V: HostValue, S: WriteSource<V>>(
    previous: Option<&IndexMap<String, V>>,
    registration: &IndexMap<String, V>,
    source: &S,
) -> IndexMap<String, V> {
    let replaced = base_fields_replaced_by(registration);
    updated(previous.cloned().unwrap_or_default(), registration, source)
        .into_iter()
        .filter(|(field, _)| !replaced.contains(&field.as_str()))
        .collect()
}

/// `update_dictionary(existing, new)`: each value of `new` that is not `None` written over `existing`, text that
/// reads as a number as that number, and a mapping over the mapping already there
fn updated<V: HostValue, S: WriteSource<V>>(
    existing: IndexMap<String, V>,
    new: &IndexMap<String, V>,
    source: &S,
) -> IndexMap<String, V> {
    new.iter()
        .filter(|(_, value)| !value.is_none())
        .fold(existing, |written, (field, value)| {
            let value = match (value.text(), value.as_map()) {
                (Some(text), _) => number_from_text(&text, source).unwrap_or_else(|| value.clone()),
                (None, Some(nested)) => {
                    let under = written
                        .get(field)
                        .and_then(HostValue::as_map)
                        .unwrap_or_default();
                    source.new_map(under.into_iter().chain(nested).collect())
                }
                (None, None) => value.clone(),
            };
            written
                .into_iter()
                .chain([(field.clone(), value)])
                .collect()
        })
}

/// `_convert_stringified_numbers`: text with an exponent or a point as `float(text)`, other text as `int(text)`,
/// `None` where that raises. An integer past `i64` stays text
fn number_from_text<V, S: WriteSource<V>>(text: &str, source: &S) -> Option<V> {
    match text.contains(['e', 'E', '.']) {
        true => litellm_python_compat::number::float(text).map(|number| source.new_float(number)),
        false => litellm_python_compat::number::int(text)
            .and_then(|number| number.to_i64())
            .map(|number| source.new_int(number)),
    }
}

fn set<V: HostValue>(fields: &IndexMap<String, V>, name: &str) -> bool {
    fields.get(name).is_some_and(|value| !value.is_none())
}

#[cfg(test)]
mod tests {
    //! Parity with Python's merge. `fixtures/registration_merge_parity.json` was captured once from Python's
    //! `model_cost_registration_write` and the kept merge, each input beside what Python returned

    use rstest::rstest;
    use serde::Deserialize;
    use serde_json::{Value, json};

    use super::*;

    const FIXTURE: &str = include_str!("../fixtures/registration_merge_parity.json");

    #[derive(Deserialize)]
    struct Fixture {
        writes: IndexMap<String, WriteCase>,
        kept: IndexMap<String, KeptCase>,
    }

    #[derive(Deserialize)]
    struct WriteCase {
        current: Option<CurrentRow>,
        base: IndexMap<String, Value>,
        registration: IndexMap<String, Value>,
        fields: IndexMap<String, Value>,
        registered_fields: BTreeSet<String>,
    }

    #[derive(Deserialize)]
    struct CurrentRow {
        registered: BTreeSet<String>,
        fields: IndexMap<String, Value>,
    }

    #[derive(Deserialize)]
    struct KeptCase {
        previous: Option<IndexMap<String, Value>>,
        registration: IndexMap<String, Value>,
        kept: IndexMap<String, Value>,
    }

    struct Json;

    impl WriteSource<Value> for Json {
        fn new_none(&self) -> Value {
            Value::Null
        }

        fn new_int(&self, number: i64) -> Value {
            json!(number)
        }

        fn new_float(&self, number: f64) -> Value {
            json!(number)
        }

        fn new_map(&self, fields: IndexMap<String, Value>) -> Value {
            Value::Object(fields.into_iter().collect())
        }
    }

    fn fixture() -> Fixture {
        serde_json::from_str(FIXTURE).unwrap()
    }

    /// Fields in the order Python wrote them, so a field written in the wrong place fails too
    fn ordered(fields: IndexMap<String, Value>) -> Vec<(String, Value)> {
        fields.into_iter().collect()
    }

    #[rstest]
    #[case::a_none_provider_in_the_base_is_left_out("a none provider in the base is left out")]
    #[case::a_cache_read_rate_clears_the_explicit_one("a cache read rate clears the explicit one")]
    #[case::a_per_second_video_rate_clears_the_flat_one(
        "a per second video rate clears the flat one"
    )]
    #[case::numbers_written_as_text("numbers written as text")]
    #[case::a_mapping_over_a_mapping("a mapping over a mapping")]
    #[case::a_none_in_the_registration("a none in the registration")]
    #[case::over_a_registered_row("over a registered row")]
    fn the_written_row_is_the_one_python_writes(#[case] name: &str) {
        let fixture = fixture();
        let case = &fixture.writes[name];
        let current = case.current.as_ref().map(|current| Current {
            fields: &current.fields,
            registered_fields: &current.registered,
        });

        let written = registration_write(current, &case.base, &case.registration, &Json);

        assert_eq!(
            (ordered(written.fields), written.registered_fields),
            (ordered(case.fields.clone()), case.registered_fields.clone())
        );
    }

    #[rstest]
    #[case::the_first_registration("the first registration")]
    #[case::over_a_kept_one_its_superseded_field_dropped(
        "over a kept one, its superseded field dropped"
    )]
    fn the_kept_registration_is_the_one_python_keeps(#[case] name: &str) {
        let fixture = fixture();
        let case = &fixture.kept[name];

        let kept = kept_registration(case.previous.as_ref(), &case.registration, &Json);

        assert_eq!(ordered(kept), ordered(case.kept.clone()));
    }
}
