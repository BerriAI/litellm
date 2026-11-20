//! Content filter guardrail (design §8.20.10). The data it ships with is in [`data`], the matching
//! engine in [`matcher`], the competitor intent checker in [`competitor`] and the guardrail driver
//! in [`driver`].

pub mod competitor;
pub mod data;
pub mod driver;
pub mod matcher;

pub use driver::{BannedKeywordsDriver, ContentFilterDriver};
