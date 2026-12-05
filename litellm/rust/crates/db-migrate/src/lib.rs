//! Applies LiteLLM's PostgreSQL migration files and keeps the Prisma migration history that existing
//! installations already have. Hosts supply connections through [`Connector`], the engine owns every statement.

mod attempt;
mod conn;
mod deploy;
mod error;
mod inert;
mod ledger;
pub mod policy;
mod recovery;
mod session;
mod settings;
mod settle;
mod source;
mod sqlx;

pub use deploy::{Resolution, Target, deploy, resolve};
pub use error::{Error, LedgerFault};
pub use inert::is_inert_migration;
pub use ledger::{TRANSACTION_ROLLED_BACK_LOG, UNCONFIRMED_LOG};
pub use recovery::recover;
pub use session::{Connector, DbError, Row, Session, SqlState, WriterRoute};
pub use settings::refuse_unenforceable;
pub use source::{MigrationSource, PrismaFolder};
pub use sqlx::{SqlxConnector, SqlxSession};
