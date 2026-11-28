//! Policy rules that do not depend on storage or on a guardrail runtime (design §8.23.2): which
//! attachments apply to a request, in which order, how a policy inherits guardrails, when its
//! condition holds, which status changes are legal, and how a pipeline's steps fold into one verdict.

pub mod block;
pub mod condition;
pub mod inherit;
pub mod matcher;
pub mod order;
pub mod pipeline;
pub mod state;
pub mod templates;
pub mod wire;
