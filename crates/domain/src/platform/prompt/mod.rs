//! Prompt management rules that do not depend on a template engine (design §8.23.1): reference
//! parsing, version selection, merging with the client request and the dotprompt role split.

pub mod allowance;
pub mod dotprompt;
pub mod merge;
pub mod reference;
pub mod select;
pub mod source;
pub mod template;
