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
    #[strum(serialize = "general_settings.maximum_spend_logs_retention_interval")]
    SpendLogsRetentionInterval,
    #[strum(serialize = "litellm_settings.store_audit_logs")]
    StoreAuditLogs,
}

/// What enforces a [`PythonEnforced`] setting, and how far porting it to Rust has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Enforcement {
    pub by: &'static str,
    pub port: &'static str,
}

const SPEND_LOG_CLEANUP: Enforcement = Enforcement {
    by: "the Python job scheduler, litellm/proxy/db/db_transaction_queue/spend_log_cleanup.py",
    port: "not yet ported to Rust",
};

const AUDIT_LOGS: Enforcement = Enforcement {
    by: "the Python management endpoints, litellm/proxy/management_helpers/audit_logs.py",
    port: "not yet ported to Rust",
};

impl PythonEnforced {
    pub const fn enforcement(self) -> Enforcement {
        match self {
            Self::SpendLogsRetentionPeriod | Self::SpendLogsRetentionInterval => SPEND_LOG_CLEANUP,
            Self::StoreAuditLogs => AUDIT_LOGS,
        }
    }

    /// A `null` retention asks Python for nothing, as `_wants_retention_job` reads it, and audit
    /// logs are on only when the setting, or `LITELLM_STORE_AUDIT_LOGS` under it, is on.
    const fn is_set(self, config: &Config) -> bool {
        let settings = &config.general_settings;
        match self {
            Self::SpendLogsRetentionPeriod => {
                matches!(settings.maximum_spend_logs_retention_period, Some(Some(_)))
            }
            Self::SpendLogsRetentionInterval => {
                matches!(
                    settings.maximum_spend_logs_retention_interval,
                    Some(Some(_))
                )
            }
            Self::StoreAuditLogs => matches!(config.litellm_settings.store_audit_logs, Some(true)),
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
    #[case::both(BOTH, vec![
        PythonEnforced::SpendLogsRetentionPeriod,
        PythonEnforced::SpendLogsRetentionInterval,
    ])]
    #[case::the_interval_alone(
        "general_settings:\n  maximum_spend_logs_retention_interval: 1d\n",
        vec![PythonEnforced::SpendLogsRetentionInterval]
    )]
    #[case::null_asks_for_nothing(
        "general_settings:\n  maximum_spend_logs_retention_period: null\n",
        vec![]
    )]
    #[case::audit_logs_on(
        "litellm_settings:\n  store_audit_logs: true\n",
        vec![PythonEnforced::StoreAuditLogs]
    )]
    #[case::audit_logs_off("litellm_settings:\n  store_audit_logs: false\n", vec![])]
    #[case::audit_logs_null("litellm_settings:\n  store_audit_logs: null\n", vec![])]
    #[case::unset("model_list: []\n", vec![])]
    fn a_setting_is_set_unless_it_is_missing_null_or_off(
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
                 general_settings.maximum_spend_logs_retention_interval (enforced by {by}, {port}), which only the \
                 Python process enforces, so the gateway cannot run without the Python proxy",
                by = SPEND_LOG_CLEANUP.by,
                port = SPEND_LOG_CLEANUP.port,
            )
        );
    }

    #[rstest]
    #[case::the_variable_alone(None, vec![PythonEnforced::StoreAuditLogs])]
    #[case::under_a_config_that_turns_them_off(Some(false), vec![])]
    fn audit_logs_turned_on_by_their_variable_are_set(
        #[case] configured: Option<bool>,
        #[case] set: Vec<PythonEnforced>,
    ) {
        let yaml = configured.map_or_else(
            || "model_list: []\n".to_owned(),
            |on| format!("litellm_settings:\n  store_audit_logs: {on}\n"),
        );
        let lookup = |name: &str| (name == "LITELLM_STORE_AUDIT_LOGS").then(|| "true".to_owned());
        let config = Config::from_yaml(&yaml).unwrap().with_environment(&lookup);

        assert_eq!(PythonEnforced::set_in(&config).collect::<Vec<_>>(), set);
    }

    #[rstest]
    fn boot_without_python_names_the_audit_logs() {
        let config = Config::from_yaml("litellm_settings:\n  store_audit_logs: true\n").unwrap();

        assert_eq!(
            Report::new(&PythonEnforced::refuse_alone(&config).unwrap_err()).to_string(),
            format!(
                "the config sets litellm_settings.store_audit_logs (enforced by {by}, {port}), which only the Python \
                 process enforces, so the gateway cannot run without the Python proxy",
                by = AUDIT_LOGS.by,
                port = AUDIT_LOGS.port,
            )
        );
    }

    #[rstest]
    fn boot_without_python_goes_on_when_nothing_is_set() {
        assert!(PythonEnforced::refuse_alone(&Config::default()).is_ok());
    }
}
