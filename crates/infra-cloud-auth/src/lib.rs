#![deny(warnings)]
#![forbid(unsafe_code)]
//! Cloud credential chains (AWS, GCP, Azure), token caching and RDS IAM tokens (§8.13).
//!
//! Per D19 the cloud SDKs are used only to acquire credentials, over their own HTTP stack and
//! only towards fixed platform endpoints; everything else goes through `litellm-infra-http`.

pub mod aws;
pub mod azure;
pub mod cache;
mod error;
pub mod gcp;
pub mod rds;

pub use error::CloudAuthError;
