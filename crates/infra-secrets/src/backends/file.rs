//! `secret://file/<path>`: reads a file of the gateway host. Only the bootstrap view of the
//! resolver reads it (design §8.13, ruling 54); errors carry the failure class, never the
//! path or the content.

use std::io::ErrorKind;

use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;

/// Reads the file at `path` and removes one trailing line break (`\n` or `\r\n`). `path` is the
/// path of a `SecretRef::File`, which only `SecretRef::from_str` builds and which is always
/// absolute without `.` or `..` segments. An empty value or non-UTF-8 content is `Malformed`, a
/// missing file `NotFound`, a permission error `Denied`, any other I/O error `Transport`.
pub fn read(path: &str) -> Result<SecretValue, SecretError> {
    let bytes = std::fs::read(path).map_err(|error| match error.kind() {
        ErrorKind::NotFound => SecretError::NotFound,
        ErrorKind::PermissionDenied => SecretError::Denied,
        _ => SecretError::Transport("secret file could not be read".to_owned()),
    })?;
    let text = String::from_utf8(bytes)
        .map_err(|_| SecretError::Malformed("secret file is not valid UTF-8".to_owned()))?;
    let value = text
        .strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .unwrap_or(text.as_str());
    if value.is_empty() {
        return Err(SecretError::Malformed("secret file is empty".to_owned()));
    }
    Ok(SecretValue::new(value.to_owned()))
}
