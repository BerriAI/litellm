//! Client media the gateway's upstream credential must not be lent to (§7.3.8 #6 to #7): a URL
//! other than `https` or an inline `data:` URL, and a file id the gateway cannot prove belongs to
//! the caller, are refused before anything is sent.

use serde_json::Value;

use crate::quirks::QuirkError;

fn refuse(quirk: &'static str, reason: &str) -> QuirkError {
    QuirkError {
        quirk,
        reason: reason.to_owned(),
    }
}

fn url_allowed(url: &str) -> bool {
    let lower = url.trim_start().to_ascii_lowercase();
    lower.starts_with("https://") || lower.starts_with("data:")
}

fn check_url(quirk: &'static str, url: &str) -> Result<(), QuirkError> {
    if url_allowed(url) {
        Ok(())
    } else {
        Err(refuse(quirk, "a media URL must be https or a data URL"))
    }
}

fn has_id(value: Option<&Value>) -> bool {
    value.is_some_and(|id| !id.is_null())
}

fn foreign_file(quirk: &'static str) -> QuirkError {
    refuse(quirk, "a file id cannot be proven to belong to the caller")
}

fn url_of(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str)
}

fn check_typed(
    quirk: &'static str,
    kind: &str,
    map: &serde_json::Map<String, Value>,
) -> Result<(), QuirkError> {
    match kind {
        "image_url" => {
            let image = map.get("image_url");
            let url = url_of(image.and_then(|i| i.get("url")).or(image));
            url.map_or(Ok(()), |u| check_url(quirk, u))
        }
        "input_image" if has_id(map.get("file_id")) => Err(foreign_file(quirk)),
        "input_image" => url_of(map.get("image_url")).map_or(Ok(()), |u| check_url(quirk, u)),
        "file" if has_id(map.get("file").and_then(|f| f.get("file_id"))) => {
            Err(foreign_file(quirk))
        }
        "input_file" if has_id(map.get("file_id")) => Err(foreign_file(quirk)),
        "input_file" => url_of(map.get("file_url")).map_or(Ok(()), |u| check_url(quirk, u)),
        "image" | "document" => check_source(quirk, map.get("source")),
        _ => Ok(()),
    }
}

/// An Anthropic content `source`: inline `base64` and `text` pass, a `url` must be https, any
/// other kind (a stored `file`) is refused.
fn check_source(quirk: &'static str, source: Option<&Value>) -> Result<(), QuirkError> {
    let Some(source) = source else {
        return Ok(());
    };
    match source.get("type").and_then(Value::as_str) {
        Some("base64" | "text" | "content") => Ok(()),
        Some("url") => url_of(source.get("url")).map_or(Ok(()), |u| check_url(quirk, u)),
        _ => Err(foreign_file(quirk)),
    }
}

/// Walks a request's messages, input or content and refuses every media reference that is not
/// inline, an https URL, or (for stored files) provably the caller's, which is never the case.
pub fn check_media(quirk: &'static str, value: &Value) -> Result<(), QuirkError> {
    match value {
        Value::Array(items) => items.iter().try_for_each(|item| check_media(quirk, item)),
        Value::Object(map) => {
            if let Some(kind) = map.get("type").and_then(Value::as_str) {
                check_typed(quirk, kind, map)?;
            }
            map.values().try_for_each(|item| check_media(quirk, item))
        }
        _ => Ok(()),
    }
}

/// `check_media` over a serializable request body for adapters outside the compat engine: a
/// refused reference is the tenant's `BadRequest`, nothing sent.
pub fn gate_content<T: serde::Serialize>(
    quirk: &'static str,
    content: &T,
) -> Result<(), litellm_ports::provider::UpstreamError> {
    use litellm_domain::router::UpstreamErrorClass;
    use litellm_ports::provider::UpstreamError;
    let refused = |class| UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    };
    let value = serde_json::to_value(content).map_err(|_| refused(UpstreamErrorClass::Server))?;
    check_media(quirk, &value).map_err(|err| {
        tracing::debug!(quirk, reason = %err.reason, "client_media_refused");
        refused(UpstreamErrorClass::BadRequest)
    })
}
