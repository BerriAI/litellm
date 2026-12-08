//! Budget scopes. A scope names the class of requests one budget applies to, and every request
//! in that class charges the scope's spend counter. This crate holds the rules with no IO: what
//! a scope may match, which scopes a request falls under, the window a counter covers, and the
//! AI tool a `User-Agent` names.

mod ai_tool;
mod counter;
mod error;
mod scope;
mod window;

pub use ai_tool::ai_tool_id;
pub use counter::{Request, ScopeCounter, counters, matching};
pub use error::Error;
pub use scope::{Anchor, GroupBy, ScopeMatch, ScopePolicy, validate_match};
pub use window::{Window, valid_duration, window};
