//! argon2id hashing in PHC form (D14). Parameters are the argon2 crate's defaults (m = 19456 KiB,
//! t = 2, p = 1, 32-byte output), which are the OWASP recommendation the design names. The work
//! runs on the blocking pool, bounded so concurrent logins cannot exhaust memory.

use std::num::NonZeroUsize;
use std::sync::Arc;

use argon2::password_hash::{PasswordHash, PasswordHasher as _, PasswordVerifier as _, SaltString};
use argon2::{Algorithm, Argon2, Params, Version};
use litellm_ports::identity::{IdpError, PasswordCheck, PasswordHasher};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use tokio::sync::Semaphore;
use tracing::Instrument;

const SALT_BYTES: usize = 16;
const FALLBACK_CONCURRENCY: usize = 2;

/// [`PasswordHasher`] with argon2id at the current parameters.
#[derive(Clone)]
pub struct Argon2Hasher {
    permits: Arc<Semaphore>,
}

impl Argon2Hasher {
    pub fn new() -> Argon2Hasher {
        let width =
            std::thread::available_parallelism().map_or(FALLBACK_CONCURRENCY, NonZeroUsize::get);
        Argon2Hasher {
            permits: Arc::new(Semaphore::new(width)),
        }
    }

    async fn on_blocking_pool<T, F>(&self, work: F) -> Result<T, IdpError>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, IdpError> + Send + 'static,
    {
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|_| IdpError::Unavailable)?;
        tokio::task::spawn_blocking(work)
            .await
            .map_err(|_| IdpError::Unavailable)?
    }
}

impl Default for Argon2Hasher {
    fn default() -> Argon2Hasher {
        Argon2Hasher::new()
    }
}

fn current() -> Argon2<'static> {
    Argon2::new(Algorithm::Argon2id, Version::V0x13, Params::DEFAULT)
}

fn hash_now(pw: &SecretValue) -> Result<String, IdpError> {
    let mut salt = [0_u8; SALT_BYTES];
    OsRng.fill_bytes(&mut salt);
    let salt = SaltString::encode_b64(&salt).map_err(|_| IdpError::Unavailable)?;
    current()
        .hash_password(pw.expose().as_bytes(), &salt)
        .map(|hash| hash.to_string())
        .map_err(|_| IdpError::Unavailable)
}

fn verify_now(pw: &SecretValue, phc: &str) -> Result<PasswordCheck, IdpError> {
    let Ok(parsed) = PasswordHash::new(phc) else {
        tracing::warn!("a stored password hash does not parse; treating it as a mismatch");
        return Ok(PasswordCheck::Mismatch);
    };
    match current().verify_password(pw.expose().as_bytes(), &parsed) {
        Ok(()) => Ok(PasswordCheck::Match {
            needs_rehash: below_current(&parsed),
        }),
        Err(argon2::password_hash::Error::Password) => Ok(PasswordCheck::Mismatch),
        Err(_) => Err(IdpError::Unavailable),
    }
}

fn below_current(stored: &PasswordHash<'_>) -> bool {
    let up_to_date = stored.algorithm == Algorithm::Argon2id.ident()
        && stored.version == Some(Version::V0x13.into())
        && Params::try_from(stored).is_ok_and(|p| {
            p.m_cost() == Params::DEFAULT_M_COST
                && p.t_cost() == Params::DEFAULT_T_COST
                && p.p_cost() == Params::DEFAULT_P_COST
        })
        && stored
            .hash
            .is_some_and(|out| out.len() == Params::DEFAULT_OUTPUT_LEN);
    !up_to_date
}

impl PasswordHasher for Argon2Hasher {
    async fn hash(&self, pw: &SecretValue) -> Result<String, IdpError> {
        let pw = pw.clone();
        self.on_blocking_pool(move || hash_now(&pw))
            .instrument(tracing::info_span!("password.hash"))
            .await
    }

    async fn verify(&self, pw: &SecretValue, phc: &str) -> Result<PasswordCheck, IdpError> {
        let pw = pw.clone();
        let phc = phc.to_owned();
        self.on_blocking_pool(move || verify_now(&pw, &phc))
            .instrument(tracing::info_span!("password.verify"))
            .await
    }
}
