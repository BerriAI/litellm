//! Settings that never touch a request because the Python proxy enforces them from its own
//! background jobs. They are honored only while the supervisor runs that proxy beside the gateway
//! with the same config. Without it nothing would enforce them, so the standalone gateway refuses
//! to start over one, and refuses every request over one a reload brings in.

use std::fmt;

use litellm_config::{Config, GeneralSettings};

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
}

/// What enforces a [`PythonEnforced`] setting, and where porting it to Rust is tracked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Enforcement {
    pub by: &'static str,
    pub tracking: &'static str,
}

const SPEND_LOG_CLEANUP: Enforcement = Enforcement {
    by: "the Python job scheduler, litellm/proxy/db/db_transaction_queue/spend_log_cleanup.py",
    tracking: "https://github.com/BerriAI/litellm/issues/55371",
};

impl PythonEnforced {
    pub const fn enforcement(self) -> Enforcement {
        match self {
            Self::SpendLogsRetentionPeriod | Self::SpendLogsRetentionInterval => SPEND_LOG_CLEANUP,
        }
    }

    /// A `null` asks Python for nothing, as `_wants_retention_job` reads it.
    const fn is_set(self, settings: &GeneralSettings) -> bool {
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
        }
    }

    pub fn set_in(config: &Config) -> impl Iterator<Item = Self> + '_ {
        <Self as strum::VariantArray>::VARIANTS
            .iter()
            .copied()
            .filter(|setting| setting.is_set(&config.general_settings))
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
            let Enforcement { by, tracking } = setting.enforcement();
            let separator = if index == 0 { "" } else { ", " };
            write!(
                f,
                "{separator}{} (enforced by {by}, porting tracked in {tracking})",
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
    fn every_setting_names_what_enforces_it_and_where_its_port_is_tracked() {
        let lacking: Vec<_> = <PythonEnforced as strum::VariantArray>::VARIANTS
            .iter()
            .filter(|setting| {
                let Enforcement { by, tracking } = setting.enforcement();
                by.trim().is_empty()
                    || !tracking.starts_with("https://github.com/BerriAI/litellm/issues/")
                    || !tracking
                        .trim_start_matches("https://github.com/BerriAI/litellm/issues/")
                        .parse::<u32>()
                        .is_ok_and(|issue| issue > 0)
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
    #[case::unset("model_list: []\n", vec![])]
    fn a_setting_is_set_unless_it_is_missing_or_null(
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
                "the config sets general_settings.maximum_spend_logs_retention_period (enforced by {by}, porting \
                 tracked in {tracking}), general_settings.maximum_spend_logs_retention_interval (enforced by {by}, \
                 porting tracked in {tracking}), which only the Python proxy enforces and which are not ported to \
                 Rust yet, so the gateway cannot run without the Python proxy",
                by = SPEND_LOG_CLEANUP.by,
                tracking = SPEND_LOG_CLEANUP.tracking,
            )
        );
    }

    #[rstest]
    fn boot_without_python_goes_on_when_nothing_is_set() {
        assert!(PythonEnforced::refuse_alone(&Config::default()).is_ok());
    }
}
