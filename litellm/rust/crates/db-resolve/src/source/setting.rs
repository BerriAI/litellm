/// The setting a database url or its fields came from, displayed and parsed as the operator writes its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::Display, strum::EnumString)]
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
