use std::{sync::Arc, time::Duration};

use litellm_db::{Call, Error, Lease};
use tokio::{
    sync::Mutex,
    task::JoinHandle,
    time::{Instant, sleep_until, timeout, timeout_at},
};

use super::{Database, DefaultSchema, Transaction, search_path_statement, set_local};

#[derive(Clone, Copy)]
pub enum TransactionMode {
    Write,
    ReadCommitted,
    Read,
    Snapshot,
}

struct Active {
    transaction: Transaction<'static>,
    path: SchemaSource,
    _lease: Option<Lease>,
}

#[derive(Clone, Copy, PartialEq)]
enum SchemaSource {
    Explicit,
    Public,
    SearchPath,
}

pub(super) struct Scope {
    active: Arc<Mutex<Option<Active>>>,
    expires: Instant,
    expiry: JoinHandle<()>,
}

fn lifecycle(operation: &'static str) -> Call {
    Call {
        call_type: "transaction",
        table: None,
        operation: Some(operation),
    }
}

fn invalid_state(reason: &'static str) -> Error {
    sqlx::Error::Protocol(reason.into()).into()
}

impl Database {
    pub(super) fn ensure_unbound(&self) -> Result<(), Error> {
        if self.scope.is_some() {
            return Err(invalid_state(
                "cannot open a separate session inside a transaction",
            ));
        }
        Ok(())
    }

    pub async fn begin_interactive(
        &self,
        mode: TransactionMode,
        max_wait: Duration,
        lifetime: Duration,
        statement_timeout_ms: Option<u32>,
        lock_timeout_ms: Option<u32>,
    ) -> Result<Self, Error> {
        self.ensure_unbound()?;
        self.run(lifecycle("begin"), || async {
            let checkout = timeout(max_wait, async {
                match mode {
                    TransactionMode::Write | TransactionMode::ReadCommitted => {
                        self.pools.writer_only().await
                    }
                    TransactionMode::Read | TransactionMode::Snapshot => self.pools.read().await,
                }
            })
            .await
            .map_err(|_| sqlx::Error::PoolTimedOut)??;
            let schema = checkout.schema;
            let (connection, lease) = checkout.into_leased_connection();
            let statement = match mode {
                TransactionMode::Write => None,
                TransactionMode::ReadCommitted => Some(sqlx::SqlStr::from_static(
                    "BEGIN ISOLATION LEVEL READ COMMITTED",
                )),
                TransactionMode::Read => Some(sqlx::SqlStr::from_static("BEGIN READ ONLY")),
                TransactionMode::Snapshot => Some(sqlx::SqlStr::from_static(
                    "BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY",
                )),
            };
            let mut transaction = Transaction {
                inner: sqlx::Transaction::begin(connection, statement).await?,
                named: self.names_statements,
            };
            let expires = Instant::now()
                .checked_add(lifetime)
                .ok_or(Error::TransactionTimedOut)?;
            let path = if let Some(schema) = schema {
                timeout_at(
                    expires,
                    set_local(&mut transaction, search_path_statement(schema)),
                )
                .await
                .map_err(|_| Error::TransactionTimedOut)??;
                SchemaSource::Explicit
            } else {
                SchemaSource::SearchPath
            };
            for setting in [
                statement_timeout_ms.map(|ms| format!("SET LOCAL statement_timeout = {ms}")),
                lock_timeout_ms.map(|ms| format!("SET LOCAL lock_timeout = {ms}")),
            ]
            .into_iter()
            .flatten()
            {
                timeout_at(expires, set_local(&mut transaction, setting))
                    .await
                    .map_err(|_| Error::TransactionTimedOut)??;
            }
            let scope = Scope::new(
                Active {
                    transaction,
                    path,
                    _lease: lease,
                },
                expires,
            );
            Ok(Self {
                scope: Some(Arc::new(scope)),
                ..self.clone()
            })
        })
        .await
    }

    pub async fn finish_interactive(&self, commit: bool) -> Result<(), Error> {
        let scope = self
            .scope
            .as_ref()
            .ok_or_else(|| invalid_state("no active transaction"))?;
        self.run(
            lifecycle(if commit { "commit" } else { "rollback" }),
            || async {
                let Some(active) = scope.active.lock().await.take() else {
                    return if commit { Err(scope.closed()) } else { Ok(()) };
                };
                scope.expiry.abort();
                if !commit {
                    active.transaction.inner.rollback().await?;
                    return Ok(());
                }
                if Instant::now() >= scope.expires {
                    return Err(Error::TransactionTimedOut);
                }
                active.transaction.inner.commit().await?;
                Ok(())
            },
        )
        .await
    }
}

impl Scope {
    fn new(transaction: Active, expires: Instant) -> Self {
        let active = Arc::new(Mutex::new(Some(transaction)));
        let idle = Arc::downgrade(&active);
        let expiry = litellm_call_scope::spawn_detached(async move {
            sleep_until(expires).await;
            if let Some(idle) = idle.upgrade() {
                drop(idle.lock().await.take());
            }
        });
        Self {
            active,
            expires,
            expiry,
        }
    }

    fn closed(&self) -> Error {
        if Instant::now() >= self.expires {
            Error::TransactionTimedOut
        } else {
            invalid_state("transaction already closed")
        }
    }

    pub(super) async fn with<T>(
        &self,
        schema: DefaultSchema,
        step: impl for<'t, 'c> AsyncFnOnce(&'t mut Transaction<'c>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut slot = self.active.lock().await;
        // Dropping an in-flight step must also drop its transaction, even if the caller catches cancellation.
        let mut active = slot.take().ok_or_else(|| self.closed())?;
        if Instant::now() >= self.expires {
            return Err(Error::TransactionTimedOut);
        }
        let value = timeout_at(self.expires, async {
            let path = match schema {
                DefaultSchema::Public => SchemaSource::Public,
                DefaultSchema::SearchPath => SchemaSource::SearchPath,
            };
            if active.path != SchemaSource::Explicit && active.path != path {
                let sql = match schema {
                    DefaultSchema::Public => search_path_statement("public"),
                    DefaultSchema::SearchPath => "SET LOCAL search_path TO DEFAULT".to_owned(),
                };
                set_local(&mut active.transaction, sql).await?;
                active.path = path;
            }
            step(&mut active.transaction).await
        })
        .await
        .map_err(|_| Error::TransactionStatementTimedOut)??;
        *slot = Some(active);
        Ok(value)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        self.expiry.abort();
    }
}
