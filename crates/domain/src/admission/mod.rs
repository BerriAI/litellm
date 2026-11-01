//! Admission rules (design §8.2, §8.24.8, §6.3; plan Task 5). The stored settings the
//! configuration snapshot carries (D14 group admission, end-user sources) are defined here so
//! the snapshot rows and the rules share one type.

pub mod end_user;
pub mod headers;
pub mod models;
pub mod priority;
pub mod scopes;
pub mod tags;
