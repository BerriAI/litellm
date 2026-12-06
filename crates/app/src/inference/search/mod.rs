//! Search tool management and the caller's view of them (design §8.23.9).

pub mod allowances;
pub mod caller;
pub mod grants;
pub mod probe;
pub mod service;

pub use allowances::{AllowanceError, SearchAllowanceFlows, SearchAllowances};
pub use caller::{
    SearchCallConfig, SearchCallParts, SearchCaller, SearchCalls, SearchReply, SearchRequest,
    ToolListing,
};
pub use probe::{ProbeCheck, ProbeError, ProbeReport, SearchToolProbe, SearchToolProbes};

pub use litellm_ports::config::Grantee;
pub use litellm_ports::platform::PolicyHolder;
pub use litellm_ports::platform::{SearchToolGrant, SearchToolSettings, StoredSearchTool};
pub use service::{
    CallableSearchTool, CreateSearchTool, SearchToolError, SearchToolFlows, SearchToolService,
};
