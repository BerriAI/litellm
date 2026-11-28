//! The search call family (design §7.2, §8.23.9).

use litellm_protocol::search;

use crate::provider::{Call, Provider, UnaryResult};

pub trait SearchProvider: Provider {
    fn search<'a>(&'a self, call: Call<'a, search::Request>) -> UnaryResult<'a, search::Response>;
}
