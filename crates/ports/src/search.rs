//! The search call family (design §7.2, §8.23.9).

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
}
