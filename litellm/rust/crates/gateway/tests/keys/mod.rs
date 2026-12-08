//! The proxy's database as a gateway test holds it: a migrated Postgres with the keys the test
//! puts in it, read through the repositories the gateway reads through.

// Shared across test targets; each target uses a different subset.
#![allow(dead_code)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use litellm_db::{Endpoint, Observer, PoolLimits, Pools, QueryEvent, SslMode};
use litellm_db_testing::MigratedPostgres;
use litellm_gateway_auth_core::Token;
use litellm_redis_store::auth_cache::{AuthCache, Settings};
use litellm_repositories::Database;
use litellm_secret_value::SecretValue;
use serde_json::{Value, json};
use url::Url;

/// The table columns of a key generated with no parameters, as `/key/generate` stores it.
const PLAIN: &str = include_str!("plain.json");

/// How many times the key view was read.
#[derive(Default)]
struct KeyReads(AtomicUsize);

impl Observer for KeyReads {
    fn record(&self, event: QueryEvent) {
        if event.call.table == Some("combined_view") {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
}

pub struct Held {
    postgres: MigratedPostgres,
    reads: Arc<KeyReads>,
}

impl Held {
    /// A database that holds no key.
    pub async fn start() -> Self {
        Self {
            postgres: MigratedPostgres::start().await.unwrap(),
            reads: Arc::default(),
        }
    }

    /// A database that holds the key of `token` alone, a plain one with `columns` set on it.
    pub async fn holding(token: &str, columns: Value) -> Self {
        let held = Self::start().await;
        held.key(token, columns).await;
        held
    }

    /// Stores the key of `token`: a plain row under the token's hash, with `columns` set on it.
    pub async fn key(&self, token: &str, columns: Value) {
        let mut row: Value = serde_json::from_str(PLAIN).unwrap();
        let fields = row.as_object_mut().unwrap();
        fields.extend(
            json!({"token": Token::new(token).hash().as_str()})
                .as_object()
                .unwrap()
                .clone(),
        );
        fields.extend(columns.as_object().unwrap().clone());
        self.insert("LiteLLM_VerificationToken", &row).await;
    }

    /// Sets each column of `columns` on the key of `token`, as a write to its row does.
    pub async fn update_key(&self, token: &str, columns: Value) {
        let assignments = columns
            .as_object()
            .unwrap()
            .keys()
            .map(|column| format!(r#""{column}" = "row"."{column}""#))
            .collect::<Vec<_>>()
            .join(", ");
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        let statement = sqlx::query(sqlx::AssertSqlSafe(format!(
            r#"UPDATE "LiteLLM_VerificationToken" SET {assignments} FROM jsonb_populate_record(NULL::"LiteLLM_VerificationToken", $1::jsonb) AS "row" WHERE "LiteLLM_VerificationToken"."token" = $2"#
        )));
        let updated = statement
            .bind(sqlx::types::Json(&columns))
            .bind(Token::new(token).hash().as_str())
            .execute(self.postgres.pool())
            .await
            .unwrap();
        assert_eq!(updated.rows_affected(), 1);
    }

    /// Maps the `claim` a JWT carries as `value` to the key of `token`, for the tokens of `issuer`
    /// or, with an empty one, of every issuer.
    pub async fn mapping(&self, issuer: &str, claim: &str, value: &str, token: &str) {
        let row = json!({
            "id": format!("{issuer}/{claim}/{value}"),
            "jwt_issuer": issuer,
            "jwt_claim_name": claim,
            "jwt_claim_value": value,
            "token": Token::new(token).hash().as_str(),
            "is_active": true,
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
        });
        self.insert("LiteLLM_JWTKeyMapping", &row).await;
    }

    /// Stores `row` in `table`, each field in the column of its name.
    pub async fn insert(&self, table: &str, row: &Value) {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        let statement = sqlx::query(sqlx::AssertSqlSafe(format!(
            r#"INSERT INTO "{table}" SELECT * FROM jsonb_populate_record(NULL::"{table}", $1::jsonb)"#
        )));
        statement
            .bind(sqlx::types::Json(row))
            .execute(self.postgres.pool())
            .await
            .unwrap();
    }

    /// Stores `row` in `table`, each field in the column of its name and every other column at its
    /// default.
    pub async fn insert_named(&self, table: &str, row: &Value) {
        let columns = row
            .as_object()
            .unwrap()
            .keys()
            .map(|column| format!(r#""{column}""#))
            .collect::<Vec<_>>()
            .join(", ");
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        let statement = sqlx::query(sqlx::AssertSqlSafe(format!(
            r#"INSERT INTO "{table}" ({columns}) SELECT {columns} FROM jsonb_populate_record(NULL::"{table}", $1::jsonb)"#
        )));
        statement
            .bind(sqlx::types::Json(row))
            .execute(self.postgres.pool())
            .await
            .unwrap();
    }

    /// Runs the fixture statements of `sql`.
    pub async fn execute(&self, sql: &'static str) {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        let statements = sqlx::raw_sql(sql);
        statements.execute(self.postgres.pool()).await.unwrap();
    }

    /// Every `LiteLLM_UserTable` row, each as an object of its columns.
    pub async fn users(&self) -> Vec<Value> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        let rows =
            sqlx::query_scalar(r#"SELECT to_jsonb(u) FROM "LiteLLM_UserTable" u ORDER BY user_id"#);
        rows.fetch_all(self.postgres.pool()).await.unwrap()
    }

    /// A transaction that holds `table` locked, so every read of it waits until it ends.
    pub async fn locking(&self, table: &str) -> sqlx::Transaction<'static, sqlx::Postgres> {
        let mut transaction = self.postgres.pool().begin().await.unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture statements are outside the compile-checked query set"
        )]
        let statement = sqlx::query(sqlx::AssertSqlSafe(format!(
            r#"LOCK TABLE "{table}" IN ACCESS EXCLUSIVE MODE"#
        )));
        statement.execute(&mut *transaction).await.unwrap();
        transaction
    }

    /// Where a config names this database, as `general_settings.database_url`.
    pub fn url(&self) -> &str {
        self.postgres.url()
    }

    /// What the gateway's auth store and its repositories run their queries on this database with.
    pub fn database(&self) -> Database {
        connected(self.postgres.url(), self.reads.clone())
    }

    /// How many times the key view was read through [`Self::database`].
    pub fn key_reads(&self) -> usize {
        self.reads.0.load(Ordering::SeqCst)
    }
}

/// The auth cache of a gateway with no coordination Redis: this process's memory alone.
pub fn memory_cache() -> Arc<AuthCache> {
    Arc::new(AuthCache::new(None, Settings::default()))
}

/// A database nothing listens on, whose every read fails.
pub fn unreachable() -> Database {
    connected(
        "postgres://postgres@127.0.0.1:1/postgres",
        Arc::<KeyReads>::default(),
    )
}

fn connected(url: &str, events: Arc<KeyReads>) -> Database {
    let options = Url::parse(url).unwrap();
    let endpoint = Endpoint {
        host: options.host_str().unwrap().to_owned(),
        port: options.port().unwrap(),
        socket: None,
        username: "postgres".to_owned(),
        password: options.password().map(SecretValue::new),
        database: "postgres".to_owned(),
        ssl_mode: SslMode::Disable,
        ssl_root_cert: None,
        ssl_client: None,
        application_name: None,
        options: Vec::new(),
        statement_cache_capacity: 100,
        pool: PoolLimits {
            max_connections: 2,
            acquire_timeout_seconds: Some(2.0),
            connect_timeout_seconds: Some(5.0),
            idle_timeout_seconds: None,
            socket_timeout_seconds: None,
        },
    };
    Database::new(
        Pools::new(&endpoint, None).unwrap(),
        events,
        None,
        endpoint.names_statements(),
    )
}
