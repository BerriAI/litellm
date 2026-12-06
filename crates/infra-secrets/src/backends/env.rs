//! `secret://env/<VAR>`: reads the process environment. This is a secret backend, not a
//! configuration source: design §8.13 keeps `secret://env/` as the only reference the bootstrap
//! credentials of the cloud secret backends accept, and appendix A.3.5 lists it as the `local`
//! backend. Listed in the strict scan's `CRATE_ENV_READS`.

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
