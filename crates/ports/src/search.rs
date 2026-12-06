//! The search call family (design §7.2, §8.23.9).

use std::collections::BTreeSet;

use litellm_protocol::search;
use url::Url;

use crate::provider::{Call, Provider, UnaryResult};

pub trait SearchProvider: Provider {
    fn search<'a>(&'a self, call: Call<'a, search::Request>) -> UnaryResult<'a, search::Response>;

    /// The base URL a search tool of this provider uses when it names none; `None` when the
    /// provider has no address of its own.
    fn default_base_url(&self) -> Option<Url> {
        None
    }

    /// The request keys outside `search::Request`'s fields this provider takes (user ruling
    /// 122); the gateway refuses every other one before the call. None by default.
    fn accepted_search_extra(&self) -> BTreeSet<String> {
        BTreeSet::new()
    }
}
