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

pub mod audit;
pub mod budgets;
pub mod cascade;
pub mod end_user_admin;
pub mod failure;
pub mod grants;
pub mod idempotent;
pub mod key_storage;
pub mod key_views;
pub mod keys;
pub mod limits;
pub mod lockout;
pub mod scope;
pub mod settings;
pub mod throttle;
pub mod me;
pub mod tenancy;
pub mod users;

pub use litellm_ports::tenancy::Actor;
