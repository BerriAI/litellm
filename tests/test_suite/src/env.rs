//! Service endpoints for the local test environment (see `tests/test_suite/ENVIRONMENT.md`).

use std::sync::OnceLock;

use url::Url;

use crate::{SupportError, workspace_root};

const PG_ADMIN_VAR: &str = "LITELLM_TEST_PG_ADMIN_URL";
const REDIS_VAR: &str = "LITELLM_TEST_REDIS_URL";
const REDIS_CLUSTER_VAR: &str = "LITELLM_TEST_REDIS_CLUSTER_URLS";

/// Resolved test service configuration.
#[derive(Debug)]
pub struct TestEnv {
    /// Admin URL of the dedicated PostgreSQL maintenance database.
    pub pg_admin_url: Url,
    /// Single-node Redis URL.
    pub redis_url: String,
    /// Optional Redis Cluster node URLs (comma-separated in the environment).
    pub redis_cluster_urls: Option<Vec<String>>,
    /// Workspace tag shared by database names and Redis key prefixes.
    pub workspace_tag: String,
}

static ENV: OnceLock<TestEnv> = OnceLock::new();

impl TestEnv {
    /// Loads the environment once per process; missing PG or Redis variables are errors.
    pub fn get() -> Result<&'static TestEnv, SupportError> {
        if let Some(env) = ENV.get() {
            return Ok(env);
        }
        let pg =
            std::env::var(PG_ADMIN_VAR).map_err(|_| SupportError::MissingService(PG_ADMIN_VAR))?;
        let redis_url =
            std::env::var(REDIS_VAR).map_err(|_| SupportError::MissingService(REDIS_VAR))?;
        let redis_cluster_urls = std::env::var(REDIS_CLUSTER_VAR).ok().map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|u| !u.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        });
        let built = TestEnv {
            pg_admin_url: Url::parse(&pg)?,
            redis_url,
            redis_cluster_urls,
            workspace_tag: xtask::db::workspace_tag(&workspace_root())?,
        };
        Ok(ENV.get_or_init(|| built))
    }
}
