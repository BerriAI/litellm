mod endpoint;
mod error;
pub mod libpq;
mod location;
pub mod pgbouncer;
mod probe;
pub mod quaint;
mod render;
mod settings;
mod source;
mod tls;

use litellm_config::GeneralSettings;
use litellm_db::ConnectOptions;
use litellm_env::Lookup;
use litellm_secrets::SecretResolver;

pub use endpoint::{Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, Rule};
pub use error::{Error, Expected, PgBouncerRefusal};
use settings::PoolSettings;
pub use source::{DatabaseUrl, Setting};
pub use tls::Settled;

const TOKEN_AUTH_FLAGS: [&str; 2] = ["IAM_TOKEN_DB_AUTH", "AZURE_POSTGRESQL_AUTH"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ignored {
    pub setting: String,
    pub consequence: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Database {
    pub writer: ConnectOptions,
    pub reader: Option<ConnectOptions>,
    pub ignored: Vec<Ignored>,
}

/// The database a gateway's `general_settings` and `DATABASE_*` variables configure, `None` when they name
/// no writer. Python reads every one of those variables straight from `os.environ`, so they come from the
/// environment under `secrets`, never from the secret manager.
pub async fn resolve(
    general: &GeneralSettings,
    secrets: &SecretResolver,
) -> Result<Option<Database>, Error> {
    let environment = secrets.environment();
    let Some(configured) = ConfiguredDatabase::read(general, environment.as_ref())? else {
        return Ok(None);
    };
    configured.resolve().await.map(Some)
}

struct ConfiguredDatabase {
    writer: DatabaseUrl,
    reader: Option<DatabaseUrl>,
    pool: PoolSettings,
}

impl ConfiguredDatabase {
    fn read(general: &GeneralSettings, environment: &dyn Lookup) -> Result<Option<Self>, Error> {
        for variable in TOKEN_AUTH_FLAGS {
            if settings::flag(variable, environment.get(variable).as_deref())? {
                return Err(Error::TokenAuth { variable });
            }
        }
        let Some(writer) = location::writer(general.database_url.as_ref(), environment)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            writer,
            reader: location::reader(environment)?,
            pool: PoolSettings::read(general, environment)?,
        }))
    }

    async fn resolve(&self) -> Result<Database, Error> {
        let (writer, writer_ignored) = resolve_endpoint(&self.writer, &self.pool.writer()).await?;
        let (reader, reader_ignored) = match &self.reader {
            Some(location) => {
                let (endpoint, ignored) = resolve_endpoint(location, &self.pool.replica()).await?;
                (Some(endpoint), ignored)
            }
            None => (None, Vec::new()),
        };
        Ok(Database {
            writer,
            reader,
            ignored: writer_ignored.into_iter().chain(reader_ignored).collect(),
        })
    }
}

/// The pool's endpoint for the final url a host connects with, named by `setting` in errors, under what the
/// host sets on top. Both hosts share it.
pub async fn interpret(
    setting: Setting,
    url: &str,
    overlay: &Overlay,
) -> Result<(ConnectOptions, Vec<Ignored>), Error> {
    resolve_endpoint(&DatabaseUrl::parse(setting, url)?, overlay).await
}

/// The TLS a url's connection uses, asking the server once where the url's request depends on its answer.
pub async fn settle(url: &DatabaseUrl) -> Settled {
    probe::settle(url.tls.clone().settling(url.server())).await
}

async fn resolve_endpoint(
    url: &DatabaseUrl,
    overlay: &Overlay,
) -> Result<(ConnectOptions, Vec<Ignored>), Error> {
    url.check_identity()?;
    url.check_one_host()?;
    endpoint::endpoint(url, overlay, settle(url).await)
}
