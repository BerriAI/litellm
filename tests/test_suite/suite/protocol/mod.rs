mod anthropic;
mod openai;
mod p4_call_families;
mod p4_stateful_families;
mod p5_search;
mod peripheral;

use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::collections::BTreeSet;

/// Parses through the text path, the one the gateway uses on request and response bodies.
fn parse<T: DeserializeOwned>(wire: Value) -> T {
    serde_json::from_str(&wire.to_string()).unwrap()
}

fn keys(value: &Value) -> BTreeSet<String> {
    value
        .as_object()
        .map(|map| map.keys().cloned().collect())
        .unwrap_or_default()
}

fn names(known: &[&str]) -> BTreeSet<String> {
    known.iter().map(|field| (*field).to_owned()).collect()
}

fn assert_round_trip<T: DeserializeOwned + Serialize>(wire: Value) {
    let parsed: T = parse(wire.clone());
    assert_eq!(serde_json::to_value(parsed).unwrap(), wire);
}

/// A fully populated request names every known field and re-serializes them all, with nothing
/// left in `extra`.
fn assert_known_fields<T: DeserializeOwned + Serialize>(wire: Value, known: &[&str]) {
    let request: T = parse(wire.clone());
    let reserialized = serde_json::to_value(&request).unwrap();
    assert_eq!(reserialized, wire);
    assert_eq!(keys(&wire), names(known));
}
