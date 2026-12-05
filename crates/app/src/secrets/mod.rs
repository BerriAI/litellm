//! Credential secrets at the application layer (§8.13).

pub mod credentials;
pub mod kek;
mod org_sealer;
mod plaintext_cache;
pub mod shred;
mod team_sealer;

pub use credentials::{CredentialService, CredentialServiceError};
pub use org_sealer::OrgSealer;
pub use plaintext_cache::PlaintextCache;
pub use team_sealer::{SealError, TeamSealer};
