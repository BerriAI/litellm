//! Passthrough rules (design §8.18.9): which request reaches which endpoint, which headers cross
//! the gateway in either direction, and which routes a key may use. Pure: no I/O.

pub mod acl;
pub mod headers;
pub mod provider;
pub mod route;
pub mod usage;
