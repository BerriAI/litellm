//! Wrapping of opaque upstream values with sealed provenance (§8.15, ADR-024).
//!
//! A wrapped value is `lcp1:<base64url(sealed provenance)>:<original opaque value>`. The prefix
//! never occurs at the start of a provider's own opaque values and separates wrapped values from
//! raw ones. A value that fails to unwrap carries no provenance and never fails the request.

use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use litellm_domain::continuity::{Provenance, decode_plain, encode_plain};
use litellm_domain::ids::TeamId;
use litellm_ports::continuity::{ProvenanceSealer, SealError};
use zeroize::Zeroizing;

const WRAP_PREFIX: &str = "lcp1:";
const SEPARATOR: char = ':';
const WARN_BURST_PER_SECOND: u32 = 10;

/// The outcome of [`unwrap`]. `NoProvenance` holds the original input: a raw opaque value, or
/// a wrapped one that failed verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unwrapped<'a> {
    Valid {
        provenance: Provenance,
        opaque: &'a str,
    },
    NoProvenance {
        opaque_or_raw: &'a str,
    },
}

/// Why a wrapped value was rejected. Only the fixed code is ever logged, because every other
/// detail (such as the KEK label in the header) is chosen by the client.
#[derive(Debug, Clone, Copy)]
enum Rejection {
    MissingSeparator,
    Encoding,
    UnknownKek,
    AuthFailed,
    Malformed,
}

impl Rejection {
    const COUNT: usize = 5;

    fn code(self) -> &'static str {
        match self {
            Self::MissingSeparator => "missing_separator",
            Self::Encoding => "encoding",
            Self::UnknownKek => "unknown_kek",
            Self::AuthFailed => "auth_failed",
            Self::Malformed => "malformed",
        }
    }

    fn slot(self) -> usize {
        match self {
            Self::MissingSeparator => 0,
            Self::Encoding => 1,
            Self::UnknownKek => 2,
            Self::AuthFailed => 3,
            Self::Malformed => 4,
        }
    }

    fn from_seal(error: SealError) -> Rejection {
        match error {
            SealError::UnknownKek(_) => Self::UnknownKek,
            SealError::KekIdTooLong | SealError::Invalid | SealError::Crypto(_) => Self::AuthFailed,
        }
    }
}

/// Per rejection code: the second the budget refers to and the warnings spent in it.
static WARN_BUDGET: Mutex<[(u64, u32); Rejection::COUNT]> = Mutex::new([(0, 0); Rejection::COUNT]);
static EPOCH: OnceLock<Instant> = OnceLock::new();

fn warn_allowed(reason: Rejection) -> bool {
    let second = EPOCH.get_or_init(Instant::now).elapsed().as_secs();
    let mut budget = WARN_BUDGET.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((window, spent)) = budget.get_mut(reason.slot()) else {
        return false;
    };
    if *window != second {
        (*window, *spent) = (second, 0);
    }
    if *spent >= WARN_BURST_PER_SECOND {
        return false;
    }
    *spent += 1;
    true
}

/// The value to return to the client. The sealer is built with a KEK id that fits the header,
/// so sealing only fails on a cryptographic error; the bare `opaque` is then returned (the item
/// loses its continuity binding) and the failure is logged.
pub fn wrap(sealer: &(impl ProvenanceSealer + ?Sized), p: &Provenance, opaque: &str) -> String {
    let plain = Zeroizing::new(encode_plain(p));
    match sealer.seal(p.team, &plain) {
        Ok(sealed) => format!(
            "{WRAP_PREFIX}{}{SEPARATOR}{opaque}",
            URL_SAFE_NO_PAD.encode(sealed)
        ),
        Err(error) => {
            tracing::error!(%error, "continuity_provenance_seal_failed");
            opaque.to_owned()
        }
    }
}

pub fn unwrap<'a>(
    sealer: &(impl ProvenanceSealer + ?Sized),
    team: TeamId,
    wrapped: &'a str,
) -> Unwrapped<'a> {
    let Some(rest) = wrapped.strip_prefix(WRAP_PREFIX) else {
        return Unwrapped::NoProvenance {
            opaque_or_raw: wrapped,
        };
    };
    match open(sealer, team, rest) {
        Ok((provenance, opaque)) => Unwrapped::Valid { provenance, opaque },
        Err(reason) => {
            if warn_allowed(reason) {
                tracing::warn!(reason = reason.code(), "continuity_provenance_invalid");
            }
            Unwrapped::NoProvenance {
                opaque_or_raw: wrapped,
            }
        }
    }
}

fn open<'a>(
    sealer: &(impl ProvenanceSealer + ?Sized),
    team: TeamId,
    rest: &'a str,
) -> Result<(Provenance, &'a str), Rejection> {
    let (sealed, opaque) = rest
        .split_once(SEPARATOR)
        .ok_or(Rejection::MissingSeparator)?;
    let sealed = URL_SAFE_NO_PAD
        .decode(sealed)
        .map_err(|_| Rejection::Encoding)?;
    let plain = sealer.open(team, &sealed).map_err(Rejection::from_seal)?;
    let provenance = decode_plain(&plain).map_err(|_| Rejection::Malformed)?;
    Ok((provenance, opaque))
}
