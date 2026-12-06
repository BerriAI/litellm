//! The one gate every entry point applies before a request body can reach an upstream that
//! carries gateway credentials: the body may not point at anything the upstream would fetch or
//! look up with the gateway's account (a URL, a file id, a stored content name). The walk covers
//! every value of the body, including the catch-all fields; only the payloads that are data for
//! the model and never interpreted by the upstream are skipped.

use serde_json::Value;

/// Keys (normalized) whose subtree is a payload the upstream does not interpret as a reference.
const OPAQUE: [&str; 10] = [
    "args",
    "response",
    "functiondeclarations",
    "responseschema",
    "inputschema",
    "input",
    "labels",
    "parameters",
    "text",
    "data",
];

/// Keys (normalized) whose string value is prose for the model, whatever it starts with.
const PROSE: [&str; 3] = ["content", "system", "description"];

/// Keys (normalized) that name a reference outright.
const POINTER_KEYS: [&str; 8] = [
    "filedata",
    "fileuri",
    "fileid",
    "cachedcontent",
    "gcsuri",
    "uri",
    "url",
    "fileurl",
];

/// Source types of an inline content source.
const INLINE_SOURCES: [&str; 3] = ["base64", "text", "content"];

/// Prefixes of a string that is a reference wherever it stands.
const POINTER_PREFIXES: [&str; 6] = [
    "gs://",
    "http://",
    "https://",
    "cachedcontents/",
    "files/",
    "s3://",
];

fn normalized(key: &str) -> String {
    key.chars()
        .filter(|c| *c != '_')
        .flat_map(char::to_lowercase)
        .collect()
}

fn points(text: &str) -> bool {
    let lower = text.trim_start().to_ascii_lowercase();
    POINTER_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

fn source_not_inline(map: &serde_json::Map<String, Value>) -> bool {
    map.get("source")
        .and_then(Value::as_object)
        .is_some_and(|source| {
            !source
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| INLINE_SOURCES.contains(&kind))
        })
}

/// What the walk lets through besides a plain value.
#[derive(Clone, Copy)]
struct Mode {
    /// Skip the subtrees of the keys the upstream does not interpret as references.
    skip_opaque: bool,
    /// A `url` whose value is an inline `data:` URL names nothing outside itself.
    data_urls: bool,
}

pub(crate) fn is_data_url(text: &str) -> bool {
    text.trim_start().to_ascii_lowercase().starts_with("data:")
}

fn walk(value: &Value, mode: Mode) -> Result<(), String> {
    match value {
        Value::Object(map) => {
            if source_not_inline(map) {
                return Err("a content `source` must be inline (`base64`)".to_owned());
            }
            for (key, child) in map {
                let key = normalized(key);
                if POINTER_KEYS.contains(&key.as_str()) {
                    let inline =
                        mode.data_urls && key == "url" && child.as_str().is_some_and(is_data_url);
                    if inline {
                        continue;
                    }
                    return Err(format!(
                        "`{key}` is not accepted: send the content inline instead of by reference"
                    ));
                }
                let prose = child.is_string() && PROSE.contains(&key.as_str());
                let opaque = mode.skip_opaque && OPAQUE.contains(&key.as_str());
                if !opaque && !prose {
                    walk(child, mode)?;
                }
            }
            Ok(())
        }
        Value::Array(items) => items.iter().try_for_each(|item| walk(item, mode)),
        Value::String(text) if points(text) => {
            Err("a reference to a remote resource is not accepted".to_owned())
        }
        _ => Ok(()),
    }
}

/// Why `value` may not go upstream, or `Ok` when it names nothing outside itself.
pub(crate) fn pointer_free(value: &Value) -> Result<(), String> {
    walk(
        value,
        Mode {
            skip_opaque: true,
            data_urls: false,
        },
    )
}

/// [`pointer_free`] for a body that has no field the upstream leaves alone: every value of it is
/// looked at, whatever its key.
pub(crate) fn pointer_free_strict(value: &Value) -> Result<(), String> {
    walk(
        value,
        Mode {
            skip_opaque: false,
            data_urls: false,
        },
    )
}

/// [`pointer_free_strict`] for a body whose references may be inline `data:` URLs (a moderated
/// image, an OCR document).
pub(crate) fn pointer_free_inline(value: &Value) -> Result<(), String> {
    walk(
        value,
        Mode {
            skip_opaque: false,
            data_urls: true,
        },
    )
}

/// A JSON document read only to find a key that an object repeats at any depth.
struct Unique;

impl<'de> serde::de::DeserializeSeed<'de> for Unique {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(UniqueVisitor)
    }
}

struct UniqueVisitor;

impl<'de> serde::de::Visitor<'de> for UniqueVisitor {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Unique)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen = std::collections::BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key) {
                return Err(serde::de::Error::custom("a key is repeated"));
            }
            map.next_value_seed(Unique)?;
        }
        Ok(())
    }
}

/// Refuses a body in which any object repeats a key. A parser that keeps the first of two equal
/// keys and one that keeps the last read different documents, so the document the gate checks
/// could differ from the one the upstream acts on.
pub(crate) fn unique_keys(body: &[u8]) -> Result<(), String> {
    use serde::de::DeserializeSeed;
    let mut reader = serde_json::Deserializer::from_slice(body);
    Unique
        .deserialize(&mut reader)
        .and_then(|()| reader.end())
        .map_err(|error| {
            if error.is_data() {
                "the request body repeats a key".to_owned()
            } else {
                "the request body is not valid JSON".to_owned()
            }
        })
}
