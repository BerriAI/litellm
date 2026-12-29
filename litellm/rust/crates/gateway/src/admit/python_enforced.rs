//! Settings that never touch a request because the Python proxy enforces them from its own
//! background jobs. They are honored only while the supervisor runs that proxy beside the gateway
//! with the same config. Without it nothing would enforce them, so the standalone gateway refuses
//! to start over one, and refuses every request over one a reload brings in.

use std::fmt;

use litellm_config::Config;

use crate::Error;

/// Whether the Python proxy runs beside the gateway with the same config, as it does when the
/// supervisor starts the gateway in front of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Companion {
    Python,
    Alone,
}

/// A setting only the Python proxy enforces, outside any request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray, strum::IntoStaticStr)]
pub enum PythonEnforced {
    #[strum(serialize = "general_settings.maximum_spend_logs_retention_period")]
    SpendLogsRetentionPeriod,
    #[strum(serialize = "general_settings.maximum_autorouter_session_retention_period")]
    AutorouterSessionRetentionPeriod,
    #[strum(serialize = "general_settings.maximum_health_check_retention_period")]
    HealthCheckRetentionPeriod,
    #[strum(serialize = "general_settings.maximum_daily_tag_spend_retention_period")]
    DailyTagSpendRetentionPeriod,
    #[strum(serialize = "general_settings.maximum_spend_logs_size")]
    SpendLogsSize,
    #[strum(serialize = "general_settings.background_health_checks")]
    BackgroundHealthChecks,
    #[strum(serialize = "general_settings.ldap_sync")]
    LdapSync,
}

/// What enforces a [`PythonEnforced`] setting, and how far porting it to Rust has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Enforcement {
    pub by: &'static str,
    pub port: &'static str,
}

const HEALTH_CHECKS: Enforcement = Enforcement {
    by: "the Python health check loop, `_run_background_health_check` in litellm/proxy/proxy_server.py",
    port: "not yet ported to Rust",
};

const LDAP_SYNC: Enforcement = Enforcement {
    by: "the Python job scheduler, litellm/proxy/common_utils/ldap_sync.py",
    port: "not yet ported to Rust",
};

const SPEND_LOG_CLEANUP: Enforcement = Enforcement {
    by: "the Python job scheduler, litellm/proxy/db/db_transaction_queue/spend_log_cleanup.py",
    port: "not yet ported to Rust",
};

impl PythonEnforced {
    pub const fn enforcement(self) -> Enforcement {
        match self {
            Self::SpendLogsRetentionPeriod
            | Self::AutorouterSessionRetentionPeriod
            | Self::HealthCheckRetentionPeriod
            | Self::DailyTagSpendRetentionPeriod
            | Self::SpendLogsSize => SPEND_LOG_CLEANUP,
            Self::BackgroundHealthChecks => HEALTH_CHECKS,
            Self::LdapSync => LDAP_SYNC,
        }
    }

    /// A `null` asks Python for nothing, as `_wants_cleanup_jobs` reads it. A size starts the
    /// retention job under `maximum_spend_logs_cleanup_cron` and its own size check job without it.
    /// An LDAP sync starts once its block is `enabled`.
    fn is_set(self, config: &Config) -> bool {
        let settings = &config.general_settings;
        match self {
            Self::SpendLogsRetentionPeriod => {
                matches!(settings.maximum_spend_logs_retention_period, Some(Some(_)))
            }
            Self::AutorouterSessionRetentionPeriod => matches!(
                settings.maximum_autorouter_session_retention_period,
                Some(Some(_))
            ),
            Self::HealthCheckRetentionPeriod => matches!(
                settings.maximum_health_check_retention_period,
                Some(Some(_))
            ),
            Self::DailyTagSpendRetentionPeriod => matches!(
                settings.maximum_daily_tag_spend_retention_period,
                Some(Some(_))
            ),
            Self::SpendLogsSize => matches!(settings.maximum_spend_logs_size, Some(Some(_))),
            Self::BackgroundHealthChecks => {
                matches!(settings.background_health_checks, Some(true))
            }
            Self::LdapSync => settings
                .additional_fields
                .get("ldap_sync")
                .and_then(|sync| sync.get("enabled"))
                .is_some_and(|enabled| enabled.as_bool() != Some(false)),
        }
    }

    pub fn set_in(config: &Config) -> impl Iterator<Item = Self> + '_ {
        <Self as strum::VariantArray>::VARIANTS
            .iter()
            .copied()
            .filter(|setting| setting.is_set(config))
    }

    /// Fails boot when the gateway runs without the Python proxy and `config` sets a setting
    /// only that proxy enforces.
    pub fn refuse_alone(config: &Config) -> Result<(), Error> {
        let unenforced = Settings(Self::set_in(config).collect());
        match unenforced.0.is_empty() {
            true => Ok(()),
            false => Err(Error::PythonEnforced(unenforced)),
        }
    }

    /// Logs the settings `config` leaves to the Python proxy beside the gateway, once at boot.
    pub fn log_delegated(config: &Config) {
        let delegated = Settings(Self::set_in(config).collect());
        if !delegated.0.is_empty() {
            tracing::info!(settings = %delegated, "the python proxy enforces these settings");
        }
    }
}

/// The [`PythonEnforced`] settings a config sets.
#[derive(Debug, PartialEq, Eq)]
pub struct Settings(Box<[PythonEnforced]>);

impl fmt::Display for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().enumerate().try_for_each(|(index, setting)| {
            let Enforcement { by, port } = setting.enforcement();
            let separator = if index == 0 { "" } else { ", " };
            write!(
                f,
                "{separator}{} (enforced by {by}, {port})",
                <&str>::from(*setting)
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use litellm_error::Report;
    use rstest::rstest;

    use super::*;

    const BOTH: &str = "general_settings:\n  maximum_spend_logs_retention_period: 7d\n  \
                        maximum_spend_logs_retention_interval: 1d\n";

    #[rstest]
    fn every_setting_names_what_enforces_it_and_how_far_its_port_has_come() {
        let lacking: Vec<_> = <PythonEnforced as strum::VariantArray>::VARIANTS
            .iter()
            .filter(|setting| {
                let Enforcement { by, port } = setting.enforcement();
                by.trim().is_empty() || port.trim().is_empty()
            })
            .collect();

        assert_eq!(lacking, Vec::<&PythonEnforced>::new());
    }

    #[rstest]
    #[case::both(BOTH, vec![PythonEnforced::SpendLogsRetentionPeriod])]
    #[case::a_zero_period(
        "general_settings:\n  maximum_spend_logs_retention_period: 0\n",
        vec![PythonEnforced::SpendLogsRetentionPeriod]
    )]
    #[case::the_interval_alone_starts_no_cleanup(
        "general_settings:\n  maximum_spend_logs_retention_interval: 1d\n",
        vec![]
    )]
    #[case::null_asks_for_nothing(
        "general_settings:\n  maximum_spend_logs_retention_period: null\n",
        vec![]
    )]
    #[case::the_autorouter_session_period(
        "general_settings:\n  maximum_autorouter_session_retention_period: 7d\n",
        vec![PythonEnforced::AutorouterSessionRetentionPeriod]
    )]
    #[case::the_health_check_period(
        "general_settings:\n  maximum_health_check_retention_period: 7\n",
        vec![PythonEnforced::HealthCheckRetentionPeriod]
    )]
    #[case::the_daily_tag_spend_period(
        "general_settings:\n  maximum_daily_tag_spend_retention_period: 30d\n",
        vec![PythonEnforced::DailyTagSpendRetentionPeriod]
    )]
    #[case::a_size_checked_on_its_own_interval(
        "general_settings:\n  maximum_spend_logs_size: 10GB\n",
        vec![PythonEnforced::SpendLogsSize]
    )]
    #[case::a_size_checked_on_the_cleanup_cron(
        "general_settings:\n  maximum_spend_logs_size: 1073741824\n  maximum_spend_logs_cleanup_cron: 0 3 * * *\n",
        vec![PythonEnforced::SpendLogsSize]
    )]
    #[case::every_trigger_null(
        "general_settings:\n  maximum_autorouter_session_retention_period: null\n  \
         maximum_health_check_retention_period: null\n  maximum_daily_tag_spend_retention_period: null\n  \
         maximum_spend_logs_size: null\n",
        vec![]
    )]
    #[case::settings_that_only_tune_a_cleanup_start_none(
        "general_settings:\n  maximum_spend_logs_cleanup_cron: 0 3 * * *\n  \
         maximum_spend_logs_cleanup_target_size: 5GB\n  maximum_spend_logs_size_check_interval: 1h\n  \
         maximum_spend_logs_cleanup_batch_size: 1000\n  maximum_spend_logs_cleanup_batch_timeout: 30\n  \
         maximum_spend_logs_cleanup_max_batches: 10\n  maximum_spend_logs_cleanup_run_budget: 600\n",
        vec![]
    )]
    #[case::audit_logs_only_routes_python_serves_write(
        "litellm_settings:\n  store_audit_logs: true\n",
        vec![]
    )]
    #[case::health_checks_on(
        "general_settings:\n  background_health_checks: true\n",
        vec![PythonEnforced::BackgroundHealthChecks]
    )]
    #[case::health_checks_written_off(
        "general_settings:\n  background_health_checks: false\n",
        vec![]
    )]
    #[case::an_ldap_sync(
        "general_settings:\n  ldap_sync:\n    enabled: true\n",
        vec![PythonEnforced::LdapSync]
    )]
    #[case::an_ldap_sync_enabled_in_text(
        "general_settings:\n  ldap_sync:\n    enabled: \"yes\"\n",
        vec![PythonEnforced::LdapSync]
    )]
    #[case::an_ldap_sync_written_off(
        "general_settings:\n  ldap_sync:\n    enabled: false\n",
        vec![]
    )]
    #[case::an_ldap_sync_never_enabled(
        "general_settings:\n  ldap_sync:\n    url: ldap://directory.test\n",
        vec![]
    )]
    #[case::unset("model_list: []\n", vec![])]
    fn a_setting_is_set_when_python_would_enforce_it(
        #[case] yaml: &str,
        #[case] set: Vec<PythonEnforced>,
    ) {
        assert_eq!(
            PythonEnforced::set_in(&Config::from_yaml(yaml).unwrap()).collect::<Vec<_>>(),
            set
        );
    }

    #[rstest]
    fn boot_without_python_names_each_setting_and_what_enforces_it() {
        let refused = PythonEnforced::refuse_alone(&Config::from_yaml(BOTH).unwrap()).unwrap_err();

        assert_eq!(
            Report::new(&refused).to_string(),
            format!(
                "the config sets general_settings.maximum_spend_logs_retention_period (enforced by {by}, {port}), \
                 which only the Python process enforces, so the gateway cannot run without the Python proxy",
                by = SPEND_LOG_CLEANUP.by,
                port = SPEND_LOG_CLEANUP.port,
            )
        );
    }

    #[rstest]
    fn boot_without_python_goes_on_when_nothing_is_set() {
        assert!(PythonEnforced::refuse_alone(&Config::default()).is_ok());
    }
}
