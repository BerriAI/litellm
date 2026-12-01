//! Builds the request-log indexes with writes flowing: `CREATE INDEX CONCURRENTLY` on a plain table or partition,
//! and on a partitioned table a metadata-only parent index `ON ONLY` the parent, one concurrent build per partition
//! and `ATTACH PARTITION` for each child. Every step reads the catalog first, so an interrupted run resumes where it
//! stopped and a second run finds nothing to do. Each step holds the coordinator lock on its own, so an index repair
//! on another replica gets in between steps instead of waiting for a whole table.

use std::{future::Future, pin::Pin, time::Duration};

use tokio::time::{Instant, sleep};

use crate::{
    Connector, Error, Session, SqlState,
    checks::{self, IndexCheck},
    conn::{self, Conn, Fault},
    request_log_indexes::{REQUEST_LOG_INDEXES, RequestLogIndex, retry_delay, text_array},
    session::identifier,
};

/// The advisory key the index builds and repairs share, `llm_mig2` read as a big-endian integer.
pub(crate) const COORDINATOR_LOCK: i64 = i64::from_be_bytes(*b"llm_mig2");
const DDL_LOCK_TIMEOUT: &str = "200ms";
/// Index builds run as long as they take, with `statement_timeout = 0`.
pub(crate) const UNBOUNDED: Duration = Duration::from_secs(31_536_000);

type Step<'a> = Pin<Box<dyn Future<Output = Result<bool, Error>> + Send + 'a>>;

/// How the build waits: attempts and handover can be shortened in tests.
#[derive(Clone, Copy, Debug)]
pub struct BuildSettings {
    pub data_check_timeout: Duration,
    pub ddl_lock_attempts: u32,
    pub lock_handover: Duration,
}

impl BuildSettings {
    pub fn new(data_check_timeout: Duration) -> Self {
        Self {
            data_check_timeout,
            ddl_lock_attempts: 10,
            lock_handover: Duration::from_secs(2),
        }
    }
}

struct Builder<'a, C> {
    connector: &'a C,
    settings: BuildSettings,
}

#[derive(Debug)]
struct IndexState {
    valid: bool,
    table: String,
}

#[derive(Debug)]
struct Equivalent {
    name: String,
    valid: bool,
}

#[derive(Debug)]
struct Child {
    name: String,
    schema: String,
    partitioned: bool,
}

fn qualified(schema: &str, name: &str) -> String {
    format!("{}.{}", identifier(schema), identifier(name))
}

fn is_true(value: Option<&str>) -> bool {
    value == Some("true")
}

/// Holds the coordinator lock for one session-level step, or answers false when another process holds it.
pub(crate) async fn try_coordinator_lock<S: Session>(conn: &mut Conn<S>) -> Result<bool, Fault> {
    let held = conn
        .scalar(
            "SELECT pg_try_advisory_lock($1::bigint)::text",
            &[Some(&COORDINATOR_LOCK.to_string())],
        )
        .await?;
    Ok(is_true(held.as_deref()))
}

pub(crate) async fn release_coordinator_lock<S: Session>(conn: &mut Conn<S>) -> Result<(), Fault> {
    conn.query(
        "SELECT pg_advisory_unlock($1::bigint)::text",
        &[Some(&COORDINATOR_LOCK.to_string())],
    )
    .await
    .map(drop)
}

async fn index_state<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    name: &str,
) -> Result<Option<IndexState>, Fault> {
    let rows = conn
        .query(
            "SELECT x.indisvalid::text, t.relname::text FROM pg_index x JOIN pg_class t ON t.oid = x.indrelid \
             WHERE x.indexrelid = to_regclass($1::text)",
            &[Some(&qualified(schema, name))],
        )
        .await?;
    Ok(rows
        .into_iter()
        .next()
        .and_then(|row| match row.as_slice() {
            [valid, Some(table)] => Some(IndexState {
                valid: is_true(valid.as_deref()),
                table: table.clone(),
            }),
            _ => None,
        }))
}

async fn equivalent_indexes<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    table: &str,
    name: &str,
    index: &RequestLogIndex,
) -> Result<Vec<Equivalent>, Fault> {
    let rows = conn
        .query(
            "SELECT i.relname::text, x.indisvalid::text \
             FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_am am ON am.oid = i.relam \
             WHERE x.indrelid = to_regclass($1::text) AND i.relname <> $2::text AND am.amname = 'btree' \
             AND NOT x.indisunique AND x.indexprs IS NULL \
             AND pg_get_expr(x.indpred, x.indrelid) IS NOT DISTINCT FROM $3::text \
             AND x.indnkeyatts = x.indnatts \
             AND NOT EXISTS (SELECT 1 FROM unnest(x.indoption::int2[]) o WHERE o <> 0) \
             AND NOT EXISTS (SELECT 1 FROM unnest(x.indclass::oid[]) c JOIN pg_opclass oc ON oc.oid = c \
               WHERE NOT oc.opcdefault) \
             AND NOT EXISTS (SELECT 1 FROM unnest(x.indcollation::oid[]) WITH ORDINALITY c(coll, ord) \
               JOIN unnest(x.indkey::int2[]) WITH ORDINALITY k(attnum, ord) ON k.ord = c.ord \
               JOIN pg_attribute a ON a.attrelid = x.indrelid AND a.attnum = k.attnum \
               WHERE c.coll <> 0 AND c.coll <> a.attcollation) \
             AND (SELECT array_agg(a.attname::text ORDER BY k.ord) \
               FROM unnest(x.indkey::int2[]) WITH ORDINALITY k(attnum, ord) \
               JOIN pg_attribute a ON a.attrelid = x.indrelid AND a.attnum = k.attnum) = $4::text[] \
             AND NOT EXISTS (SELECT 1 FROM pg_inherits WHERE inhrelid = x.indexrelid) \
             ORDER BY x.indisvalid DESC, i.relname",
            &[
                Some(&qualified(schema, table)),
                Some(name),
                index.predicate(),
                Some(&text_array(&index.columns())),
            ],
        )
        .await?;
    Ok(rows
        .into_iter()
        .filter_map(|row| match row.as_slice() {
            [Some(name), valid] => Some(Equivalent {
                name: name.clone(),
                valid: is_true(valid.as_deref()),
            }),
            _ => None,
        })
        .collect())
}

/// Renames a valid index of the same definition under another name, an operator's hand-built copy say, to the
/// expected name instead of building a second one. RENAME is a catalog change that lets writes through.
async fn adopt_equivalent<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    table: &str,
    name: &str,
    index: &RequestLogIndex,
) -> Result<bool, Fault> {
    let found = equivalent_indexes(conn, schema, table, name, index).await?;
    let Some(equivalent) = found.into_iter().find(|found| found.valid) else {
        return Ok(false);
    };
    tracing::info!(
        "Renaming the equivalent index {} on {table} to {name} instead of building a second one",
        equivalent.name
    );
    conn.batch(&format!(
        "ALTER INDEX {} RENAME TO {}",
        qualified(schema, &equivalent.name),
        identifier(name)
    ))
    .await?;
    Ok(true)
}

/// Logs every other index of the same definition with the statement that removes it. Dropping is the
/// operator's call: a second copy costs writes and disk, never results.
async fn report_second_copies<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    table: &str,
    name: &str,
    index: &RequestLogIndex,
    concurrently: bool,
) -> Result<(), Fault> {
    let drop = if concurrently {
        "DROP INDEX CONCURRENTLY"
    } else {
        "DROP INDEX"
    };
    for copy in equivalent_indexes(conn, schema, table, name, index).await? {
        tracing::warn!(
            "Index {} on {table} is a second copy of {name} and only costs writes and disk; remove it with: {drop} {}",
            copy.name,
            qualified(schema, &copy.name)
        );
    }
    Ok(())
}

async fn children_without_the_index<S: Session>(
    conn: &mut Conn<S>,
    schema: &str,
    table: &str,
    index: &str,
) -> Result<Vec<Child>, Fault> {
    let rows = conn
        .query(
            "SELECT child.relname::text, n.nspname::text, (child.relkind = 'p')::text \
             FROM pg_inherits i JOIN pg_class child ON child.oid = i.inhrelid \
             JOIN pg_namespace n ON n.oid = child.relnamespace \
             WHERE i.inhparent = to_regclass($1::text) AND NOT EXISTS ( \
               SELECT 1 FROM pg_inherits attached JOIN pg_index x ON x.indexrelid = attached.inhrelid \
               WHERE attached.inhparent = to_regclass($2::text) AND x.indrelid = child.oid) \
             ORDER BY child.relname",
            &[Some(&qualified(schema, table)), Some(&qualified(schema, index))],
        )
        .await?;
    Ok(rows
        .into_iter()
        .filter_map(|row| match row.as_slice() {
            [Some(name), Some(schema), partitioned] => Some(Child {
                name: name.clone(),
                schema: schema.clone(),
                partitioned: is_true(partitioned.as_deref()),
            }),
            _ => None,
        })
        .collect())
}

/// What a step under the coordinator lock does.
enum Locked<'a> {
    BuildLeaf {
        schema: &'a str,
        table: &'a str,
        name: &'a str,
        index: &'a RequestLogIndex,
    },
    CreateParent {
        schema: &'a str,
        table: &'a str,
        name: &'a str,
        index: &'a RequestLogIndex,
    },
    Attach {
        schema: &'a str,
        parent: &'a str,
        child: &'a Child,
        child_index: &'a str,
    },
}

impl<C: Connector> Builder<'_, C> {
    async fn locked<S: Session>(
        &self,
        conn: &mut Conn<S>,
        step: Locked<'_>,
    ) -> Result<bool, Error> {
        if !try_coordinator_lock(conn).await? {
            tracing::info!(
                "Another process holds the migration lock, leaving the request-log indexes to the next index build"
            );
            return Ok(false);
        }
        let result = self.run_locked(conn, step).await;
        release_coordinator_lock(conn).await?;
        result
    }

    async fn run_locked<S: Session>(
        &self,
        conn: &mut Conn<S>,
        step: Locked<'_>,
    ) -> Result<bool, Error> {
        match step {
            Locked::BuildLeaf {
                schema,
                table,
                name,
                index,
            } => {
                self.build_leaf_locked(conn, schema, table, name, index)
                    .await
            }
            Locked::CreateParent {
                schema,
                table,
                name,
                index,
            } => {
                if adopt_equivalent(conn, schema, table, name, index).await? {
                    return Ok(true);
                }
                conn.batch(&format!(
                    "CREATE INDEX IF NOT EXISTS {} ON ONLY {} {}",
                    identifier(name),
                    qualified(schema, table),
                    index.definition()
                ))
                .await?;
                Ok(true)
            }
            Locked::Attach {
                schema,
                parent,
                child,
                child_index,
            } => {
                conn.batch(&format!(
                    "ALTER INDEX {} ATTACH PARTITION {}",
                    qualified(schema, parent),
                    qualified(&child.schema, child_index)
                ))
                .await?;
                tracing::info!(
                    "Attached index {child_index} on partition {} to {parent}",
                    child.name
                );
                Ok(true)
            }
        }
    }

    /// Runs a step with a short lock_timeout, so DDL that waits for open transactions holds new writes back for
    /// at most that long, retrying with capped backoff and holding the migration lock per attempt only.
    async fn with_bounded_lock<'s, S: Session>(
        &self,
        conn: &mut Conn<S>,
        step: impl Fn() -> Locked<'s>,
        what: &str,
    ) -> Result<bool, Error> {
        for attempt in 0..self.settings.ddl_lock_attempts {
            let jitter = rand::Rng::gen_range(&mut rand::thread_rng(), 0.5..=1.0);
            sleep(retry_delay(attempt, jitter)).await;
            conn.batch(&format!("SET lock_timeout = '{DDL_LOCK_TIMEOUT}'"))
                .await?;
            let result = self.locked(conn, step()).await;
            conn.batch("SET lock_timeout = 0").await?;
            match result {
                Err(Error::Query(error)) if error.sqlstate == Some(SqlState::LockNotAvailable) => {
                    tracing::info!("Waiting for open transactions before {what}");
                }
                other => return other,
            }
        }
        tracing::warn!(
            "Could not get the lock for {what} without holding writes back, leaving it for the next index build"
        );
        Ok(false)
    }

    async fn build_leaf_locked<S: Session>(
        &self,
        conn: &mut Conn<S>,
        schema: &str,
        table: &str,
        name: &str,
        index: &RequestLogIndex,
    ) -> Result<bool, Error> {
        match index_state(conn, schema, name).await? {
            Some(existing) if existing.table != table => {
                tracing::warn!(
                    "Index {name} already exists on {} rather than {table}, leaving it alone",
                    existing.table
                );
                return Ok(false);
            }
            Some(existing) if existing.valid => return Ok(true),
            Some(_) => {
                tracing::info!(
                    "Dropping the invalid index {name} left by an interrupted build on {table}"
                );
                conn.batch(&format!(
                    "DROP INDEX CONCURRENTLY {}",
                    qualified(schema, name)
                ))
                .await?;
            }
            None => {
                if adopt_equivalent(conn, schema, table, name, index).await? {
                    return Ok(true);
                }
            }
        }
        tracing::info!("Building index {name} on {table} concurrently");
        let build = conn
            .batch(&format!(
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS {} ON {} {}",
                identifier(name),
                qualified(schema, table),
                index.definition()
            ))
            .await;
        if let Err(fault) = build {
            if !matches!(&fault, Fault::Db(error) if error.sqlstate == Some(SqlState::ProgramLimitExceeded))
            {
                return Err(fault.into());
            }
            if index_state(conn, schema, name)
                .await?
                .is_some_and(|index| index.table == table && !index.valid)
            {
                conn.batch(&format!(
                    "DROP INDEX CONCURRENTLY {}",
                    qualified(schema, name)
                ))
                .await?;
            }
            let columns = index.columns();
            let check = IndexCheck {
                schema,
                table,
                index: name,
                columns: &columns,
            };
            let Some(finding) =
                checks::check_index(self.connector, &check, self.settings.data_check_timeout)
                    .await?
            else {
                return Err(fault.into());
            };
            tracing::warn!(
                "Not building index {name} on {table}. {}",
                checks::report(&check, &finding)
            );
            return Ok(false);
        }
        Ok(index_state(conn, schema, name)
            .await?
            .is_some_and(|built| built.valid))
    }

    /// Builds one plain table's or partition's index. The catalog is read again under the lock, so a replica that
    /// saw an invalid index before the lock finds the valid one another replica just built and leaves it.
    async fn build_leaf<S: Session>(
        &self,
        conn: &mut Conn<S>,
        schema: &str,
        table: &str,
        name: &str,
        index: &RequestLogIndex,
    ) -> Result<bool, Error> {
        let current = index_state(conn, schema, name).await?;
        if !current.is_some_and(|current| current.valid && current.table == table) {
            let step = Locked::BuildLeaf {
                schema,
                table,
                name,
                index,
            };
            if !self.locked(conn, step).await? {
                return Ok(false);
            }
            sleep(self.settings.lock_handover).await;
        }
        report_second_copies(conn, schema, table, name, index, true).await?;
        Ok(true)
    }

    fn build_partitioned<'a, S: Session>(
        &'a self,
        conn: &'a mut Conn<S>,
        schema: &'a str,
        table: &'a str,
        name: &'a str,
        index: &'a RequestLogIndex,
    ) -> Step<'a> {
        Box::pin(async move {
            match index_state(conn, schema, name).await? {
                Some(existing) if existing.table != table => {
                    tracing::warn!(
                        "Index {name} already exists on {} rather than {table}, leaving it alone",
                        existing.table
                    );
                    return Ok(false);
                }
                Some(_) => {}
                None => {
                    let created = self
                        .with_bounded_lock(
                            conn,
                            || Locked::CreateParent {
                                schema,
                                table,
                                name,
                                index,
                            },
                            &format!("creating the parent index {name}"),
                        )
                        .await?;
                    if !created {
                        return Ok(false);
                    }
                }
            }
            for child in children_without_the_index(conn, schema, table, name).await? {
                if !self.attach_child(conn, schema, name, &child, index).await? {
                    return Ok(false);
                }
            }
            if !index_state(conn, schema, name)
                .await?
                .is_some_and(|built| built.valid)
            {
                return Ok(false);
            }
            report_second_copies(conn, schema, table, name, index, false).await?;
            Ok(true)
        })
    }

    async fn attach_child<S: Session>(
        &self,
        conn: &mut Conn<S>,
        schema: &str,
        parent: &str,
        child: &Child,
        index: &RequestLogIndex,
    ) -> Result<bool, Error> {
        let child_index = index.partition_index_name(&child.name);
        let built = if child.partitioned {
            self.build_partitioned(conn, &child.schema, &child.name, &child_index, index)
                .await?
        } else {
            self.build_leaf(conn, &child.schema, &child.name, &child_index, index)
                .await?
        };
        if !built {
            return Ok(false);
        }
        self.with_bounded_lock(
            conn,
            || Locked::Attach {
                schema,
                parent,
                child,
                child_index: &child_index,
            },
            &format!("attaching {child_index}"),
        )
        .await
    }

    async fn ensure<S: Session>(
        &self,
        conn: &mut Conn<S>,
        schema: &str,
        index: &RequestLogIndex,
    ) -> Result<bool, Error> {
        let kind = conn
            .scalar(
                "SELECT (c.relkind = 'p')::text FROM pg_class c WHERE c.oid = to_regclass($1::text)",
                &[Some(&qualified(schema, index.table))],
            )
            .await?;
        match kind.as_deref() {
            None => {
                tracing::info!(
                    "Table {} does not exist yet, skipping index {}",
                    index.table,
                    index.name
                );
                Ok(true)
            }
            Some("true") => {
                self.build_partitioned(conn, schema, index.table, index.name, index)
                    .await
            }
            Some(_) => {
                self.build_leaf(conn, schema, index.table, index.name, index)
                    .await
            }
        }
    }
}

/// Builds every index in `indexes` that is missing or invalid. Never fails: a problem is logged and left for the
/// next build, and the answer says whether every index ended up valid.
pub async fn build_request_log_indexes<C: Connector>(
    connector: &C,
    schema: &str,
    indexes: &[RequestLogIndex],
    settings: BuildSettings,
) -> bool {
    let builder = Builder {
        connector,
        settings,
    };
    let built = async {
        let mut conn = conn::open(Instant::now() + UNBOUNDED, connector.coordinator()).await?;
        conn.batch("SET statement_timeout = 0").await?;
        let mut all = true;
        for index in indexes {
            all &= builder.ensure(&mut conn, schema, index).await?;
        }
        Ok::<_, Error>(all)
    }
    .await;
    match built {
        Ok(true) => {
            tracing::info!("Request-log indexes are all in place");
            true
        }
        Ok(false) => {
            tracing::warn!(
                "Some request-log indexes are not in place yet, leaving them for the next index build"
            );
            false
        }
        Err(error) => {
            tracing::warn!(
                "Could not build the request-log indexes, leaving them for the next index build: {}",
                litellm_error::Report::new(&error)
            );
            false
        }
    }
}

/// [`build_request_log_indexes`] over every index the migration job owns.
pub async fn build_all_request_log_indexes<C: Connector>(
    connector: &C,
    schema: &str,
    settings: BuildSettings,
) -> bool {
    build_request_log_indexes(connector, schema, &REQUEST_LOG_INDEXES, settings).await
}
