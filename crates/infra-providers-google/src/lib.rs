#![deny(warnings)]
#![forbid(unsafe_code)]
//! Google Gemini API provider adapters (design §7.3.8): `generateContent` and the Live API.

mod live;
mod native;

pub use native::{GEMINI, GoogleAdapter, GoogleDeps};
