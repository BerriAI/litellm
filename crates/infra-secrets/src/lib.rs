#![deny(warnings)]
#![forbid(unsafe_code)]
//! `secret://` resolution (§8.13): backend dispatch and a read cache that keeps only successes;
//! the KEK ring and envelope encryption of credential records.

pub mod backends;
pub mod cache;
mod envelope;
mod keyring;
pub mod provenance;
mod resolver;
pub mod writers;

pub use cache::ReadCache;
pub use keyring::{KekConfig, KeyRing, KeyRingSubkeys, SubkeyPurpose};
pub use resolver::{
    AwsSecretsConfig, AzureSecretsConfig, BackendOverrides, BootstrapSecrets, CyberArkConfig,
    GcpSecretsConfig, Resolver, SecretsConfig, VaultAuth, VaultConfig,
};
