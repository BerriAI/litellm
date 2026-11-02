//! Identity providers, role mapping and login decisions (§8.21.2–§8.21.6), all pure.

pub mod jwt;
pub mod login;
pub mod mapping;
pub mod network;
pub mod password;
pub mod provider;
pub mod session;
pub mod throttle;
pub mod webhook;

/// A platform authentication setting outside its allowed range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum PolicyError {
    #[error("`{field}` is out of range")]
    OutOfRange { field: &'static str },
}

fn within(ok: bool, field: &'static str) -> Result<(), PolicyError> {
    if ok {
        Ok(())
    } else {
        Err(PolicyError::OutOfRange { field })
    }
}
