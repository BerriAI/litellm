use std::fmt;
use std::path::Path;

use cryptoki::context::{CInitializeArgs, CInitializeFlags, Pkcs11};
use cryptoki::error::{Error as CkError, RvError};
use cryptoki::mechanism::Mechanism;
use cryptoki::mechanism::eddsa::{EddsaParams, EddsaSignatureScheme};
use cryptoki::object::{Attribute, AttributeType, KeyType, ObjectClass, ObjectHandle};
use cryptoki::session::{Session, UserType};
use cryptoki::slot::Slot;
use cryptoki::types::AuthPin;
use litellm_domain::license::document::KeyPurpose;
use litellm_util::secret::SecretValue;

use crate::sign::{Ed25519Signer, SignError};

/// DER `OCTET STRING` header of a 32-byte `CKA_EC_POINT` (PKCS#11 3.0 §2.3.6).
const EC_POINT_DER_PREFIX: [u8; 2] = [0x04, 0x20];

/// An Ed25519 key pair on a PKCS#11 token, signing with `CKM_EDDSA` (plan D9). The PIN is
/// used only for login and is not retained.
pub struct Pkcs11Signer {
    session: Session,
    private_key: ObjectHandle,
    public_key: [u8; 32],
    key_id: String,
    purpose: KeyPurpose,
}

impl fmt::Debug for Pkcs11Signer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pkcs11Signer")
            .field("key_id", &self.key_id)
            .field("purpose", &self.purpose)
            .finish_non_exhaustive()
    }
}

fn device(e: CkError) -> SignError {
    SignError::Device(e.to_string())
}

impl Pkcs11Signer {
    /// Logs into the token labelled `token_label` and locates the key pair labelled
    /// `key_label`, refusing a private key unless it is sensitive and non-extractable and always was
    /// (`CKA_ALWAYS_SENSITIVE`, `CKA_NEVER_EXTRACTABLE`) (§8.17.11).
    pub fn open(
        module: &Path,
        token_label: &str,
        pin: SecretValue,
        key_label: &str,
        key_id: String,
        purpose: KeyPurpose,
    ) -> Result<Pkcs11Signer, SignError> {
        let pkcs11 = Pkcs11::new(module).map_err(device)?;
        match pkcs11.initialize(CInitializeArgs::new(CInitializeFlags::OS_LOCKING_OK)) {
            Ok(()) | Err(CkError::Pkcs11(RvError::CryptokiAlreadyInitialized, _)) => {}
            Err(e) => return Err(device(e)),
        }
        let session = pkcs11
            .open_ro_session(token_slot(&pkcs11, token_label)?)
            .map_err(device)?;
        match session.login(UserType::User, Some(&AuthPin::from(pin.expose()))) {
            Ok(()) | Err(CkError::Pkcs11(RvError::UserAlreadyLoggedIn, _)) => {}
            Err(e) => return Err(device(e)),
        }
        drop(pin);
        let private_key = find_key(&session, ObjectClass::PRIVATE_KEY, key_label)?;
        require_non_exportable(&session, private_key, key_label)?;
        let public_handle = find_key(&session, ObjectClass::PUBLIC_KEY, key_label)?;
        let public_key = ed25519_point(&session, public_handle, key_label)?;
        Ok(Pkcs11Signer {
            session,
            private_key,
            public_key,
            key_id,
            purpose,
        })
    }
}

fn token_slot(pkcs11: &Pkcs11, label: &str) -> Result<Slot, SignError> {
    let slots = pkcs11.get_slots_with_token().map_err(device)?;
    let labelled = slots
        .into_iter()
        .map(|slot| {
            pkcs11
                .get_token_info(slot)
                .map(|info| (slot, info.label() == label))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(device)?;
    let matching: Vec<Slot> = labelled
        .into_iter()
        .filter_map(|(slot, hit)| hit.then_some(slot))
        .collect();
    match matching.as_slice() {
        [slot] => Ok(*slot),
        other => Err(SignError::TokenLookup {
            label: label.to_owned(),
            found: other.len(),
        }),
    }
}

fn find_key(session: &Session, class: ObjectClass, label: &str) -> Result<ObjectHandle, SignError> {
    let found = session
        .find_objects(&[
            Attribute::Class(class),
            Attribute::KeyType(KeyType::EC_EDWARDS),
            Attribute::Label(label.as_bytes().to_vec()),
        ])
        .map_err(device)?;
    match found.as_slice() {
        [handle] => Ok(*handle),
        other => Err(SignError::KeyLookup {
            class: if class == ObjectClass::PRIVATE_KEY {
                "private key"
            } else {
                "public key"
            },
            label: label.to_owned(),
            found: other.len(),
        }),
    }
}

fn require_non_exportable(
    session: &Session,
    key: ObjectHandle,
    label: &str,
) -> Result<(), SignError> {
    let attributes = session
        .get_attributes(
            key,
            &[
                AttributeType::Extractable,
                AttributeType::NeverExtractable,
                AttributeType::Sensitive,
                AttributeType::AlwaysSensitive,
            ],
        )
        .map_err(device)?;
    let protected = [
        Attribute::Extractable(false),
        Attribute::NeverExtractable(true),
        Attribute::Sensitive(true),
        Attribute::AlwaysSensitive(true),
    ]
    .iter()
    .all(|required| attributes.contains(required));
    if protected {
        Ok(())
    } else {
        Err(SignError::ExportableKey(label.to_owned()))
    }
}

/// `CKA_EC_POINT` of an Ed25519 key: the DER `OCTET STRING` PKCS#11 3.0 specifies, or the raw
/// 32 bytes some tokens return.
fn ed25519_point(session: &Session, key: ObjectHandle, label: &str) -> Result<[u8; 32], SignError> {
    let attributes = session
        .get_attributes(key, &[AttributeType::EcPoint])
        .map_err(device)?;
    attributes
        .into_iter()
        .find_map(|attribute| match attribute {
            Attribute::EcPoint(point) => Some(point),
            _ => None,
        })
        .and_then(|point| {
            let raw = point.strip_prefix(&EC_POINT_DER_PREFIX).unwrap_or(&point);
            <[u8; 32]>::try_from(raw).ok()
        })
        .ok_or_else(|| SignError::BadPublicKey(label.to_owned()))
}

impl Ed25519Signer for Pkcs11Signer {
    fn key_id(&self) -> &str {
        &self.key_id
    }

    fn purpose(&self) -> KeyPurpose {
        self.purpose
    }

    fn public_key(&self) -> [u8; 32] {
        self.public_key
    }

    fn sign(&self, message: &[u8]) -> Result<[u8; 64], SignError> {
        let mechanism = Mechanism::Eddsa(EddsaParams::new(EddsaSignatureScheme::Pure));
        let signature = self
            .session
            .sign(&mechanism, self.private_key, message)
            .map_err(device)?;
        <[u8; 64]>::try_from(signature.as_slice()).map_err(|_| {
            SignError::Device("token returned a signature that is not 64 bytes".to_owned())
        })
    }
}
