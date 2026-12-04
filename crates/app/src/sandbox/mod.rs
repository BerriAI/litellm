//! Harness and sandbox features of the gateway (design §8.23.6).

pub mod billing;
pub mod code_exec;
pub mod interception;
pub mod profiles;
pub mod session;
pub mod turns;

pub use billing::{
    BillingScope, ExecutionCharge, ExecutionScope, PriceVersionSource, SandboxBilling,
    SandboxBillingError, SandboxTerms, SessionBilling, SessionEnd, TurnReport, TurnSettlement,
};
pub use litellm_ports::config::Grantee;
pub use litellm_ports::platform::{
    AdmittedSandboxPrice, SandboxProfileGrant, StoredHarnessSession, StoredSandboxProfile,
    StoredSandboxTool,
};
pub use profiles::{
    CreateTool, DeriveProfile, RegisterProfile, SandboxError, SandboxProfileFlows,
    SandboxProfileService,
};
pub use session::{
    CreateSession, HarnessReaper, HarnessSessionSource, SessionCaller, SessionConfig, SessionError,
    SessionParts, SessionService,
};
pub use turns::{HarnessFlows, HarnessTurns, TurnEvents, TurnInput};
