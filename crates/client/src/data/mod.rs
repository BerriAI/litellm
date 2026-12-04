//! Typed calls of the data plane (`/v1/*`). They use the virtual key the client was built with.

mod chat;
mod models;
mod sessions;
mod utils;

pub use chat::ChatStream;
pub use sessions::SessionSummary;
pub use utils::UtilsClient;

use crate::builder::Client;

pub struct DataClient<'a> {
    pub(crate) client: &'a Client,
}

impl Client {
    pub fn data(&self) -> DataClient<'_> {
        DataClient { client: self }
    }
}

impl<'a> DataClient<'a> {
    pub fn utils(&self) -> UtilsClient<'a> {
        UtilsClient {
            client: self.client,
        }
    }
}
