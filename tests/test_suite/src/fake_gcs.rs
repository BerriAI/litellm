//! The Google Cloud Storage flavor of the fake object store: the XML API paths, with a bearer
//! token required.

use crate::SupportError;
use crate::fake_s3::Auth;
pub use crate::fake_s3::{FakeObjectStore, Received, egress_to};

pub const TOKEN: &str = "gcs-test-token";

/// A store that requires `Authorization: Bearer <TOKEN>`.
pub async fn start() -> Result<FakeObjectStore, SupportError> {
    FakeObjectStore::start(Auth::Bearer(TOKEN.to_owned())).await
}
