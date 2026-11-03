//! KEK ring (§8.13, D17): the loaded key-encryption keys by id, and HKDF subkeys derived
//! from them.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use hkdf::Hkdf;
use litellm_domain::secret_ref::SecretRef;
pub use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::secrets::{
    EnvelopeError, KekId, KekState, SecretError, SecretResolver, SubkeySource,
};
use litellm_util::secret::SecretValue;
use sha2::Sha256;
use zeroize::Zeroizing;

/// AES-256 key length.
pub(crate) const KEY_LEN: usize = 32;

/// Prefix of the HKDF `info` of every subkey; the purpose name follows.
const SUBKEY_INFO_PREFIX: &str = "litellm-subkey-v1|";

/// One configured KEK: its id and where its base64 material is resolved from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KekConfig {
    pub id: KekId,
    pub source: SecretRef,
}

/// The loaded KEKs. Key material is zeroized on drop and never rendered: `Debug` lists ids.
pub struct KeyRing {
    keks: BTreeMap<KekId, Zeroizing<[u8; KEY_LEN]>>,
}

impl fmt::Debug for KeyRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyRing")
            .field(
                "kek_ids",
                &self.keks.keys().map(|id| &id.0).collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl KeyRing {
    /// Resolves every configured KEK; ids must be unique and each value must be the base64 of
    /// 32 bytes.
    pub async fn load(
        cfgs: &[KekConfig],
        resolver: &impl SecretResolver,
    ) -> Result<KeyRing, EnvelopeError> {
        let mut ring = KeyRing {
            keks: BTreeMap::new(),
        };
        for cfg in cfgs {
            let material = resolver
                .resolve(&cfg.source)
                .await
                .map_err(EnvelopeError::Resolve)?;
            ring = ring.merge(KeyRing::from_material(cfg.id.clone(), material)?)?;
        }
        Ok(ring)
    }

    /// A ring holding one KEK; `key` is the base64 (standard alphabet) of 32 bytes.
    pub fn from_material(id: KekId, key: SecretValue) -> Result<KeyRing, EnvelopeError> {
        let decoded = Zeroizing::new(STANDARD.decode(key.expose()).map_err(|_| {
            EnvelopeError::Resolve(SecretError::Malformed(
                "kek material is not valid base64".to_owned(),
            ))
        })?);
        let mut material = Zeroizing::new([0u8; KEY_LEN]);
        if decoded.len() != KEY_LEN {
            return Err(EnvelopeError::KekLength);
        }
        material.copy_from_slice(&decoded);
        Ok(KeyRing {
            keks: BTreeMap::from([(id, material)]),
        })
    }

    /// The union of both rings; an id present in both is `DuplicateKek`.
    pub fn merge(mut self, other: KeyRing) -> Result<KeyRing, EnvelopeError> {
        for (id, material) in other.keks {
            if self.keks.contains_key(&id) {
                return Err(EnvelopeError::DuplicateKek(id));
            }
            self.keks.insert(id, material);
        }
        Ok(self)
    }

    pub fn kek_ids(&self) -> BTreeSet<KekId> {
        self.keks.keys().cloned().collect()
    }

    /// HKDF-SHA256 of the KEK (no salt) with `info = "litellm-subkey-v1|<purpose>"`.
    pub fn derive_subkey(
        &self,
        kek: &KekId,
        purpose: SubkeyPurpose,
    ) -> Result<Zeroizing<[u8; KEY_LEN]>, EnvelopeError> {
        let hk = Hkdf::<Sha256>::new(None, self.kek(kek)?);
        let info = format!("{SUBKEY_INFO_PREFIX}{}", purpose.name());
        let mut subkey = Zeroizing::new([0u8; KEY_LEN]);
        hk.expand(info.as_bytes(), subkey.as_mut_slice())
            .map_err(|_| EnvelopeError::Decrypt)?;
        Ok(subkey)
    }

    /// The material of `id`.
    pub(crate) fn kek(&self, id: &KekId) -> Result<&[u8; KEY_LEN], EnvelopeError> {
        self.keks
            .get(id)
            .map(|material| &**material)
            .ok_or_else(|| EnvelopeError::KekMissing(id.clone()))
    }
}

/// [`SubkeySource`] over a [`KeyRing`] that follows the KEK rotation state: the active KEK first,
/// then the rotation target when this instance holds it. `follow` is called whenever the
/// persisted state is read again.
pub struct KeyRingSubkeys {
    ring: Arc<KeyRing>,
    selection: RwLock<(KekId, Option<KekId>)>,
}

impl KeyRingSubkeys {
    pub fn new(ring: Arc<KeyRing>, state: &KekState) -> KeyRingSubkeys {
        KeyRingSubkeys {
            ring,
            selection: RwLock::new((state.active.clone(), state.target.clone())),
        }
    }

    pub fn follow(&self, state: &KekState) {
        let mut selection = self
            .selection
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        *selection = (state.active.clone(), state.target.clone());
    }
}

impl SubkeySource for KeyRingSubkeys {
    fn subkeys(
        &self,
        purpose: SubkeyPurpose,
    ) -> Result<Vec<Zeroizing<[u8; KEY_LEN]>>, EnvelopeError> {
        let (active, target) = self
            .selection
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let mut keys = vec![self.ring.derive_subkey(&active, purpose)?];
        let held_target = target
            .filter(|t| *t != active)
            .and_then(|t| self.ring.derive_subkey(&t, purpose).ok());
        keys.extend(held_target);
        Ok(keys)
    }
}
