//! Per-test PostgreSQL databases inside the owned `litellm_rust_*` namespace.

use xtask::db::{DbKind, DbTarget, owned_db_name};

use crate::{SupportError, check_case, env::TestEnv};

/// A freshly created database, dropped when the value is dropped.
#[derive(Debug)]
pub struct TestDb {
    target: DbTarget,
}

impl TestDb {
    /// Creates an empty uniquely named database; `case` must be one plain path component.
    pub fn empty(case: &str) -> Result<TestDb, SupportError> {
        check_case(case)?;
        let env = TestEnv::get()?;
        let target = DbTarget {
            admin_url: env.pg_admin_url.clone(),
            name: owned_db_name(&env.workspace_tag, &DbKind::Case(ulid::Ulid::new())),
        };
        xtask::db::create(&target, None)?;
        Ok(TestDb { target })
    }

    /// Connection URL of this database.
    pub fn url(&self) -> String {
        self.target.url().to_string()
    }

    /// Database name.
    pub fn name(&self) -> &str {
        &self.target.name
    }
}

impl Drop for TestDb {
    fn drop(&mut self) {
        if let Err(err) = xtask::db::drop(&self.target) {
            eprintln!("failed to drop test database {}: {err}", self.target.name);
        }
    }
}
