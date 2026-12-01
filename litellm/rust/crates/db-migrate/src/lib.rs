//! Applies LiteLLM's PostgreSQL migration files and keeps the Prisma migration history that existing
//! installations already have. Hosts supply connections through [`Connector`], the engine owns every statement.

mod attempt;
mod checks;
mod conn;
mod deploy;
mod dry_run;
mod error;
mod index_build;
mod inert;
mod ledger;
pub mod policy;
mod recovery;
mod repair;
mod replica_identity;
mod request_log_indexes;
mod session;
mod settings;
mod settle;
mod source;
mod sqlx;
mod startup;
mod timeouts;

pub use checks::{Finding, IndexCheck, btree_max_entry_bytes, check_index, report as check_report};
pub use deploy::{Resolution, Target, deploy, resolve};
pub use dry_run::{Applied, BASELINE_REQUIRED, DryRun, Rejected, dry_run, transactional};
pub use error::{Error, LedgerFault};
pub use index_build::{BuildSettings, build_all_request_log_indexes, build_request_log_indexes};
pub use inert::is_inert_migration;
pub use ledger::{TRANSACTION_ROLLED_BACK_LOG, UNCONFIRMED_LOG};
pub use recovery::recover;
pub use repair::repair_invalid_indexes;
pub use replica_identity::apply_replica_identity_full;
pub use request_log_indexes::{REQUEST_LOG_INDEXES, RequestLogIndex};
pub use session::{Connector, DbError, Maintenance, Row, Session, SqlState, WriterRoute};
pub use settings::refuse_unenforceable;
pub use source::{MigrationSource, PrismaFolder};
pub use sqlx::{SqlxConnector, SqlxSession};
pub use startup::{DEPLOY_ATTEMPTS, Startup, run_startup};
pub use timeouts::Timeouts;
