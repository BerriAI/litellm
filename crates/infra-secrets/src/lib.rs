#![deny(warnings)]
#![forbid(unsafe_code)]
//! `secret://` resolution (§8.13): backend dispatch and a read cache that keeps only successes.

pub mod backends;
pub mod cache;
mod resolver;

pub use cache::ReadCache;
pub use resolver::{
    AwsSecretsConfig, AzureSecretsConfig, BackendOverrides, CyberArkConfig, GcpSecretsConfig,
    Resolver, SecretsConfig, VaultAuth, VaultConfig,
};
