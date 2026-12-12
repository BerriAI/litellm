//! The prompt cache breakpoints LiteLLM adds to a call. A deployment's policy lists marks in the
//! order the planner prefers them, each request format reads its request into a prompt and aims
//! the policy at it, and a candidate is placed only when the prompt with it still holds every
//! rule of the provider's mark format, at the lifetime the model offers for what it asks.

mod format;
mod lifetime;
mod messages;
mod plan;
mod policy;
mod prompt;
mod rules;

pub use format::{CacheLimits, Counted, MarkFormat, Sections};
pub use lifetime::{Lifetime, Lifetimes};
pub use messages::{NoTtl, Placed, place_messages};
pub use policy::Policy;
