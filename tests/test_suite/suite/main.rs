#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod workspace;

mod xtask;

mod util;

mod domain;

#[path = "../support/mod.rs"]
mod support;
