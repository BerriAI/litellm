#![deny(warnings)]
#![forbid(unsafe_code)]
//! Cloud credential chains (AWS, GCP, Azure), token caching and RDS IAM tokens (§8.13).
//!
//! Per D19 the cloud SDKs are used only to acquire credentials, over their own HTTP stack and
//! only towards fixed platform endpoints; everything else goes through `litellm-infra-http`.
//!
//! Ambient host identity (AWS default chain, GCP application default credentials, Azure
//! managed/workload identity) is for operator global-scope configuration only. Tenant
//! (Org-scope) credentials cannot reference host identity
//! (`litellm_domain::credential::validate_scope` enforces it), and callers must never pass a
//! tenant-supplied `role_arn` together with ambient identity. Server chains never shell out to
//! CLI tools (`gcloud`, `az`, `azd`).

pub mod aws;
pub mod azure;
pub mod cache;
pub mod client_credentials;
pub mod device_flow;
mod error;
pub mod gcp;
pub mod gdch;
pub mod ibm_iam;
pub mod identity;
pub mod oci;
pub mod rds;
pub mod token_http;
pub mod workload_identity;

pub use error::CloudAuthError;
pub use identity::CloudIdentities;
