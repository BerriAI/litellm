//! Provenance of replayable upstream state (§8.15, ADR-024): the plaintext that the gateway seals
//! into the opaque values it returns to clients, and its binary encoding.

use ulid::Ulid;

use crate::ids::{CredentialId, TeamId};
use crate::router::ContinuityDomain;

const VERSION: u8 = 1;
const TAG_CREDENTIAL: u8 = 0;
const TAG_PROVIDER_FAMILY: u8 = 1;

/// Where an opaque value came from: the continuity domain that may replay it, the team it was
/// issued to, and when.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    pub domain: ContinuityDomain,
    pub team: TeamId,
    pub issued_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProvenanceError {
    #[error("provenance is truncated")]
    Truncated,
    #[error("unsupported provenance version {0}")]
    UnknownVersion(u8),
    #[error("unknown continuity domain tag {0}")]
    UnknownDomain(u8),
    #[error("provider family is not valid utf-8")]
    InvalidFamily,
    #[error("provenance has trailing bytes")]
    TrailingBytes,
}

/// `version (1) || team (16) || issued_at_ms (8, big endian) || tag (1) || body`, where the body
/// is the 16 credential id bytes or the utf-8 provider family.
pub fn encode_plain(p: &Provenance) -> Vec<u8> {
    let mut out = Vec::with_capacity(26 + 16);
    out.push(VERSION);
    out.extend_from_slice(&p.team.ulid().to_bytes());
    out.extend_from_slice(&p.issued_at_ms.to_be_bytes());
    match &p.domain {
        ContinuityDomain::Credential(id) => {
            out.push(TAG_CREDENTIAL);
            out.extend_from_slice(&id.ulid().to_bytes());
        }
        ContinuityDomain::ProviderFamily(family) => {
            out.push(TAG_PROVIDER_FAMILY);
            out.extend_from_slice(family.as_bytes());
        }
    }
    out
}

fn take<const N: usize>(bytes: &[u8]) -> Result<([u8; N], &[u8]), ProvenanceError> {
    bytes
        .split_first_chunk::<N>()
        .map(|(head, rest)| (*head, rest))
        .ok_or(ProvenanceError::Truncated)
}

pub fn decode_plain(bytes: &[u8]) -> Result<Provenance, ProvenanceError> {
    let ([version], rest) = take::<1>(bytes)?;
    if version != VERSION {
        return Err(ProvenanceError::UnknownVersion(version));
    }
    let (team, rest) = take::<16>(rest)?;
    let (issued_at, rest) = take::<8>(rest)?;
    let ([tag], body) = take::<1>(rest)?;
    let domain = match tag {
        TAG_CREDENTIAL => {
            let (id, trailing) = take::<16>(body)?;
            if !trailing.is_empty() {
                return Err(ProvenanceError::TrailingBytes);
            }
            ContinuityDomain::Credential(CredentialId::new(Ulid::from_bytes(id)))
        }
        TAG_PROVIDER_FAMILY => ContinuityDomain::ProviderFamily(
            String::from_utf8(body.to_vec()).map_err(|_| ProvenanceError::InvalidFamily)?,
        ),
        other => return Err(ProvenanceError::UnknownDomain(other)),
    };
    Ok(Provenance {
        domain,
        team: TeamId::new(Ulid::from_bytes(team)),
        issued_at_ms: u64::from_be_bytes(issued_at),
    })
}
