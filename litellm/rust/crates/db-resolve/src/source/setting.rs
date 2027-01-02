use std::fmt;

/// The setting a database url or its fields came from, displayed and parsed as the operator writes its name.
#[derive(Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum Setting {
    DatabaseUrl,
    DirectUrl,
    DatabaseUrlReadReplica,
    #[strum(serialize = "general_settings.database_url")]
    GeneralSettingsDatabaseUrl,
    DatabaseHost,
    DatabaseHostReadReplica,
}

/// The name in quotes, because the standalone gateway prints a startup error with `Debug`.
impl fmt::Debug for Setting {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_string(), formatter)
    }
}
