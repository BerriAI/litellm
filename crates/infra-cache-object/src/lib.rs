#![deny(warnings)]
#![forbid(unsafe_code)]
//! Object storage as the L2 response cache (design §8.5, plan Task 37, OD-2): `CacheStore` over
//! S3, Google Cloud Storage and Azure Blob. The value is ciphertext sealed by `app::cache` under
//! the team key; the object is named `cache/<team>/<digest hex>` (a team id and hex digits only,
//! so a key can neither traverse a path nor name another bucket), and its metadata carries
//! `stored_at_ms` and `ttl_s`. The TTL check on read is authoritative: an expired object is a
//! miss and is deleted best-effort; a lifecycle rule on the bucket (deployment side) only
//! reclaims space. The bucket, the host and the credentials come from the bootstrap
//! configuration alone.

pub mod azure_blob;
pub mod gcs;
mod object;
pub mod s3;

pub use azure_blob::{AzureBlobCacheStore, AzureBlobConfig};
pub use gcs::{GcsCacheStore, GcsConfig};
pub use object::{AccessToken, ListPage, ObjectCache, ObjectLimits};
pub use s3::{S3CacheStore, S3Config};
