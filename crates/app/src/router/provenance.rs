//! Wrapping of opaque upstream values with sealed provenance (§8.15, ADR-024).
//!
//! A wrapped value is `lcp1:<base64url(sealed provenance)>:<original opaque value>`. The prefix
//! never occurs at the start of a provider's own opaque values and separates wrapped values from
//! raw ones. A value that fails to unwrap carries no provenance and never fails the request.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use litellm_domain::continuity::{Provenance, ProvenanceError, decode_plain, encode_plain};
use litellm_domain::ids::TeamId;
use litellm_ports::continuity::{ProvenanceSealer, SealError};

const WRAP_PREFIX: &str = "lcp1:";
const SEPARATOR: char = ':';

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

#[derive(Debug, thiserror::Error)]
enum InvalidProvenance {
    #[error("missing separator")]
    MissingSeparator,
    #[error("sealed part is not base64url")]
    Encoding,
    #[error(transparent)]
    Seal(#[from] SealError),
    #[error(transparent)]
    Plain(#[from] ProvenanceError),
    #[error("team does not match the request")]
    TeamMismatch,
}

/// The value to return to the client. When sealing fails the bare `opaque` is returned (the item
/// loses its continuity binding) and the failure is logged.
pub fn wrap(sealer: &impl ProvenanceSealer, p: &Provenance, opaque: &str) -> String {
    match sealer.seal(p.team, &encode_plain(p)) {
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

pub fn unwrap<'a>(sealer: &impl ProvenanceSealer, team: TeamId, wrapped: &'a str) -> Unwrapped<'a> {
    let Some(rest) = wrapped.strip_prefix(WRAP_PREFIX) else {
        return Unwrapped::NoProvenance {
            opaque_or_raw: wrapped,
        };
    };
    match open(sealer, team, rest) {
        Ok((provenance, opaque)) => Unwrapped::Valid { provenance, opaque },
        Err(reason) => {
            tracing::warn!(%reason, "continuity_provenance_invalid");
            Unwrapped::NoProvenance {
                opaque_or_raw: wrapped,
            }
        }
    }
}

fn open<'a>(
    sealer: &impl ProvenanceSealer,
    team: TeamId,
    rest: &'a str,
) -> Result<(Provenance, &'a str), InvalidProvenance> {
    let (sealed, opaque) = rest
        .split_once(SEPARATOR)
        .ok_or(InvalidProvenance::MissingSeparator)?;
    let sealed = URL_SAFE_NO_PAD
        .decode(sealed)
        .map_err(|_| InvalidProvenance::Encoding)?;
    let provenance = decode_plain(&sealer.open(team, &sealed)?)?;
    if provenance.team != team {
        return Err(InvalidProvenance::TeamMismatch);
    }
    Ok((provenance, opaque))
}
