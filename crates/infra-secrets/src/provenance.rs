//! AES-256-GCM sealing of continuity provenance (§8.15, ADR-024, D38).
//!
//! Sealed layout: `version (1) || kek id length (1) || kek id || nonce || ciphertext || tag`.
//! The key is the KEK's `SourceEncoding` subkey and the associated data is the team id followed by
//! the header (`version || kek id length || kek id`), so the
//! KEK that sealed a value stays identifiable and rotation keeps old values readable while the
//! old KEK is loaded.

use std::collections::BTreeMap;
use std::fmt;

use litellm_domain::ids::TeamId;
use litellm_ports::continuity::{ProvenanceSealer, SealError};
use litellm_ports::secrets::{EnvelopeError, KekId};
use zeroize::Zeroizing;

use crate::envelope::{open_with, seal_with};
use crate::keyring::{KEY_LEN, KeyRing, SubkeyPurpose};

const VERSION: u8 = 1;
const MAX_KEK_ID_LEN: usize = 255;

/// Seals under the active KEK and opens under any KEK of the ring it was built from.
pub struct KeyRingSealer {
    active: KekId,
    subkeys: BTreeMap<KekId, Zeroizing<[u8; KEY_LEN]>>,
}

impl fmt::Debug for KeyRingSealer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyRingSealer")
            .field("active", &self.active.0)
            .field(
                "kek_ids",
                &self.subkeys.keys().map(|id| &id.0).collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl KeyRingSealer {
    /// Derives the `SourceEncoding` subkey of every KEK in `ring`; `active` must be one of them.
    pub fn new(ring: &KeyRing, active: KekId) -> Result<KeyRingSealer, SealError> {
        if active.0.len() > MAX_KEK_ID_LEN {
            return Err(SealError::KekIdTooLong);
        }
        let subkeys = ring
            .kek_ids()
            .into_iter()
            .map(|id| {
                ring.derive_subkey(&id, SubkeyPurpose::SourceEncoding)
                    .map(|key| (id, key))
            })
            .collect::<Result<BTreeMap<_, _>, EnvelopeError>>()?;
        if !subkeys.contains_key(&active) {
            return Err(SealError::UnknownKek(active.0));
        }
        Ok(KeyRingSealer { active, subkeys })
    }
}

/// `team id || header`, so the version and KEK label are authenticated with the payload.
fn aad(team: TeamId, header: &[u8]) -> Vec<u8> {
    let mut aad = team.to_string().into_bytes();
    aad.extend_from_slice(header);
    aad
}

impl ProvenanceSealer for KeyRingSealer {
    fn seal(&self, team: TeamId, plain: &[u8]) -> Result<Vec<u8>, SealError> {
        let kek_id = self.active.0.as_bytes();
        let kek_id_len = u8::try_from(kek_id.len()).map_err(|_| SealError::KekIdTooLong)?;
        let key = self
            .subkeys
            .get(&self.active)
            .ok_or_else(|| SealError::UnknownKek(self.active.0.clone()))?;
        let mut out = Vec::with_capacity(2 + kek_id.len() + plain.len() + 28);
        out.push(VERSION);
        out.push(kek_id_len);
        out.extend_from_slice(kek_id);
        let body = seal_with(key, &aad(team, &out), plain)?;
        out.extend_from_slice(&body);
        Ok(out)
    }

    fn open(&self, team: TeamId, sealed: &[u8]) -> Result<Zeroizing<Vec<u8>>, SealError> {
        let (&[version, kek_id_len], rest) =
            sealed.split_first_chunk::<2>().ok_or(SealError::Invalid)?;
        if version != VERSION {
            return Err(SealError::Invalid);
        }
        let (kek_id, body) = rest
            .split_at_checked(usize::from(kek_id_len))
            .ok_or(SealError::Invalid)?;
        let kek_id = String::from_utf8(kek_id.to_vec()).map_err(|_| SealError::Invalid)?;
        let header = sealed
            .get(..2 + usize::from(kek_id_len))
            .ok_or(SealError::Invalid)?;
        let key = self
            .subkeys
            .get(&KekId(kek_id.clone()))
            .ok_or(SealError::UnknownKek(kek_id))?;
        open_with(key, &aad(team, header), body).map_err(|_| SealError::Invalid)
    }
}
