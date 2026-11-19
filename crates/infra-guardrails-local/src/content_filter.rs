//! Content filter guardrail (design §8.20.10). The data it ships with is in [`data`], the matching
//! engine in [`matcher`] and the competitor intent checker in [`competitor`].

pub mod competitor;
pub mod data;
pub mod matcher;
