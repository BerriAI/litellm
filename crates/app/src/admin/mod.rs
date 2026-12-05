//! Management use cases (design §8.11).

/// Declares the trait the HTTP layer takes for a use case and implements it by forwarding every
/// method to the inherent method of the same name, so the signatures are written once.
macro_rules! flows {
    (
        $(#[$meta:meta])*
        $trait:ident for $ty:ty, impl [$($gen:tt)*] where [$($wh:tt)*] {
            $( fn $name:ident(&self $(, $arg:ident: $argty:ty)* $(,)?) -> $ret:ty; )*
        }
    ) => {
        $(#[$meta])*
        pub trait $trait: Send + Sync + 'static {
            $( fn $name(&self $(, $arg: $argty)*) -> impl std::future::Future<Output = $ret> + Send; )*
        }

        impl<$($gen)*> $trait for $ty where $($wh)* {
            $( async fn $name(&self $(, $arg: $argty)*) -> $ret { <$ty>::$name(self $(, $arg)*).await } )*
        }
    };
}

pub mod analytics;
pub mod audit;
pub mod billing_import;
pub mod billing_ops;
pub mod budgets;
pub mod cache;
pub mod cascade;
pub mod catalog;
pub mod credentials;
pub mod end_user_admin;
pub mod exports;
pub mod external_logs;
pub mod failure;
pub mod grants;
pub mod health;
pub mod idempotent;
pub mod key_storage;
pub mod key_views;
pub mod keys;
pub mod limits;
pub mod lockout;
pub mod me;
pub mod model_hub;
pub mod models;
pub mod passthrough;
pub mod plugins;
pub mod pricing;
pub mod provider_budgets;
pub mod provider_connections;
pub mod provider_specs;
pub mod public_catalog;
pub mod release_check;
pub mod request_logs;
pub mod routing;
pub mod scope;
pub mod settings;
pub mod spend;
pub mod system;
pub mod tenancy;
pub mod throttle;
pub mod users;

pub use litellm_ports::tenancy::Actor;

/// The port types the management routes build their requests from and read their replies as, so
/// the HTTP layer names them through the use cases and not through the ports.
pub mod types {
    pub use litellm_ports::config::Grantee;
    pub use litellm_ports::tenancy::{
        AccessGroupMember, AccessGroupRow, BulkFailure, CascadeEffects, CascadeMode,
        EndUserAdminRow, GrantFilter, GrantRow, LimitSource, LimitTarget, MemberRow, MemberSet,
        NewGrant, NewMembership, NewServiceAccount, NewTag, NewTeam, NewUser, OrgPatch, OrgRow,
        ProjectPatch, ProjectRow, ServiceAccountPatch, ServiceAccountRow, TagCleanup, TagRow,
        TeamDetail, TeamPatch, TeamRow, TemplateRow, TenancyError, UserFilter, UserPatch, UserRow,
    };
}
