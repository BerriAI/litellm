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

/// Why `value` may not go upstream, or `Ok` when it names nothing outside itself.
pub(crate) fn pointer_free(value: &Value) -> Result<(), String> {
    match value {
        Value::Object(map) => {
            if source_not_inline(map) {
                return Err("a content `source` must be inline (`base64`)".to_owned());
            }
            for (key, child) in map {
                let key = normalized(key);
                if POINTER_KEYS.contains(&key.as_str()) {
                    return Err(format!(
                        "`{key}` is not accepted: send the content inline instead of by reference"
                    ));
                }
                let prose = child.is_string() && PROSE.contains(&key.as_str());
                if !OPAQUE.contains(&key.as_str()) && !prose {
                    pointer_free(child)?;
                }
            }
            Ok(())
        }
        Value::Array(items) => items.iter().try_for_each(pointer_free),
        Value::String(text) if points(text) => {
            Err("a reference to a remote resource is not accepted".to_owned())
        }
        _ => Ok(()),
    }
}
