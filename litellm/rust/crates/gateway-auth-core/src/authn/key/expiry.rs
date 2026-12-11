use jiff::Timestamp;

use crate::{KeyDenial, token::Shown};

use super::{KeyRecord, KeySettings};

pub(super) fn expiry_denial(
    key: &KeyRecord,
    now: Timestamp,
    shown: Shown<'_>,
    settings: &KeySettings,
) -> Option<KeyDenial> {
    key.expires
        .filter(|expires| *expires < now)
        .map(|expires| KeyDenial::Expired {
            expires,
            now,
            key: shown.abbreviate_api_key(settings.min_custom_key_length),
        })
}

/// What the key row alone settles, before any read about who holds it.
pub(super) fn usable(
    key: &KeyRecord,
    now: Timestamp,
    shown: Shown<'_>,
    settings: &KeySettings,
) -> Result<(), KeyDenial> {
    if key.blocked {
        return Err(KeyDenial::Blocked);
    }
    if let Some(denial) = expiry_denial(key, now, shown, settings) {
        return Err(denial);
    }
    if key.token.is_none() {
        return Err(KeyDenial::NoToken);
    }
    Ok(())
}
