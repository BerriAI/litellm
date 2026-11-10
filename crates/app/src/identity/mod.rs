//! Identity: the API authentication chain (design §8.21.8, D3), the identity directory and
//! provider administration (§8.21.2, §8.21.3, D5).

pub mod api_auth;
pub mod bearer;
pub mod diagnostics;
pub mod directory;
pub mod domains;
pub mod local;
pub mod login;
pub mod onboarding;
pub mod providers;
pub mod scim;
pub mod sessions;
pub mod sso;
