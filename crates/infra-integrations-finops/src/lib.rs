#![deny(warnings)]
#![forbid(unsafe_code)]
//! Integration drivers that report usage to a billing or cost destination the tenant names
//! (design §8.19.2 D). Every send goes through the egress the framework hands in.

mod usage;

pub mod focus;
pub mod focus_export;
pub mod spend_export;

pub mod cloudzero;
pub mod datadog_cost;
pub mod lago;
pub mod mavvrik;
pub mod openmeter;
pub mod ternary;
pub mod vantage;

pub use usage::signed_target;
