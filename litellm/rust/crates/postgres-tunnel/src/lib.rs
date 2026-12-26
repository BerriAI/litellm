//! Lets a Postgres client use a database without its password: the tunnel answers the client's opening messages, logs
//! in to the database itself, and then passes everything both ways while it notes what each statement did.

mod error;
mod frames;
mod login;
mod opening;
mod tunnel;
mod upstream;

pub use error::Error;
pub use tunnel::{Done, serve};
pub use upstream::{Encryption, Login, Target};
