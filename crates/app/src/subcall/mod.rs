//! Calls the gateway makes for a request it is already serving (a classifier, an embedding, a
//! compaction, a judge). Each is a call of its own through the whole pipeline, so none of them
//! can reach a model without admission and the hard budgets (§8.23, common conventions).

pub mod runner;

pub(crate) use runner::internal_inbound;
pub use runner::{
    EmbedReply, OcrReply, SubCallError, SubCallOpts, SubCallParent, SubCallReply, SubCallRunner,
    SubCallShape, UnbookedEmbed, UnbookedReply, UnbookedRerank, UnbookedRerankReply,
};
