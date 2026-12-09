use crate::{
    Error, Expected,
    source::{Authority, DatabaseUrl, Key, Query, Scheme, Setting, SslModeText},
};
use litellm_env::Lookup;
use litellm_secret_value::SecretValue;
const PREFIX: &str = "DATABASE_";
const REPLICA_SUFFIX: &str = "_READ_REPLICA";

macro_rules! fields {
    ($($field:ident),* $(,)?) => {
        /// Each field is the `DATABASE_<FIELD>` variable, and `DATABASE_<FIELD>_READ_REPLICA` on the replica.
        struct Fields {
            $($field: Option<String>,)*
        }

        impl Fields {
            fn read(environment: &dyn Lookup, suffix: &str) -> Self {
                Self {
                    $($field: environment.truthy(&format!(
                        "{PREFIX}{}{suffix}",
                        stringify!($field).to_uppercase()
                    )),)*
                }
            }
        }
    };
}

fields!(
    url,
    host,
    port,
    user,
    username,
    password,
    name,
    schema,
    sslmode,
    sslrootcert
);

impl Fields {
    fn writer(environment: &dyn Lookup) -> Self {
        Self::read(environment, "")
    }

    fn replica(environment: &dyn Lookup) -> Self {
        let own = Self::read(environment, REPLICA_SUFFIX);
        let writer = Self::writer(environment);
        Self {
            url: own.url,
            host: own.host,
            port: own.port.or(writer.port),
            user: own
                .user
                .or(own.username)
                .or(writer.user)
                .or(writer.username),
            username: None,
            password: own.password.or(writer.password),
            name: own.name.or(writer.name),
            schema: own.schema.or(writer.schema),
            sslmode: writer.sslmode,
            sslrootcert: writer.sslrootcert,
        }
    }

    fn location(self, setting: Setting) -> Result<Option<DatabaseUrl>, Error> {
        let (Some(host), Some(username), Some(database)) =
            (self.host, self.user.or(self.username), self.name)
        else {
            return Ok(None);
        };
        let port = self
            .port
            .map(|text| {
                text.trim().parse().map_err(|_| Error::Invalid {
                    setting: format!("{setting} port"),
                    expected: Expected::Port,
                })
            })
            .transpose()?;
        let verified: &'static str = SslModeText::VerifyFull.into();
        let sslmode = self
            .sslmode
            .or_else(|| self.sslrootcert.as_ref().map(|_| verified.to_owned()));
        let query: Query = [
            (Key::Schema, self.schema),
            (Key::Sslmode, sslmode),
            (Key::Sslrootcert, self.sslrootcert),
        ]
        .into_iter()
        .filter_map(|(key, value)| value.map(|value| (key, value)))
        .collect();
        Ok(Some(DatabaseUrl::from_fields(
            setting,
            Authority {
                scheme: Scheme::Postgresql,
                host: host.to_lowercase(),
                port,
                username,
                password: self.password.map(SecretValue::new),
                database: Some(database),
            },
            query,
        )))
    }
}

pub(crate) fn writer(
    configured: Option<&SecretValue>,
    environment: &dyn Lookup,
) -> Result<Option<DatabaseUrl>, Error> {
    let configured = configured
        .map(SecretValue::expose)
        .filter(|url| !url.is_empty());
    if let Some(url) = configured {
        return DatabaseUrl::parse(Setting::GeneralSettingsDatabaseUrl, url).map(Some);
    }
    let fields = Fields::writer(environment);
    if let Some(url) = &fields.url {
        return DatabaseUrl::parse(Setting::DatabaseUrl, url).map(Some);
    }
    fields.location(Setting::DatabaseHost)
}

pub(crate) fn reader(environment: &dyn Lookup) -> Result<Option<DatabaseUrl>, Error> {
    let fields = Fields::replica(environment);
    if let Some(url) = &fields.url {
        return DatabaseUrl::parse(Setting::DatabaseUrlReadReplica, url).map(Some);
    }
    fields.location(Setting::DatabaseHostReadReplica)
}
