//! Harness and sandbox features of the gateway (design §8.23.6).

pub mod profiles;

pub use litellm_ports::config::Grantee;
pub use litellm_ports::platform::{
    AdmittedSandboxPrice, SandboxProfileGrant, StoredSandboxProfile, StoredSandboxTool,
};
pub use profiles::{
    CreateTool, DeriveProfile, RegisterProfile, SandboxError, SandboxProfileFlows,
    SandboxProfileService,
};
