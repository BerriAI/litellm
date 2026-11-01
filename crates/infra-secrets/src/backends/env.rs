//! `secret://env/<VAR>`: reads the process environment.

use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;

/// An unset variable is `NotFound`; a non-UTF-8 or empty value is `Malformed` (never echoed).
pub fn read(var: &str) -> Result<SecretValue, SecretError> {
    let raw = std::env::var_os(var).ok_or(SecretError::NotFound)?;
    if raw.is_empty() {
        return Err(SecretError::Malformed(
            "environment variable is empty".to_owned(),
        ));
    }
    raw.into_string()
        .map(SecretValue::new)
        .map_err(|_| SecretError::Malformed("environment variable is not valid UTF-8".to_owned()))
}
