//! The time budgets a migration run reads from the environment, under the names deployments already set. A value
//! that is not a positive number of seconds falls back to the default with a warning, since a zero or infinite one
//! would disable the bound it configures.

use std::time::Duration;

use litellm_env::Lookup;

pub const DEPLOY_TIMEOUT_VARIABLE: &str = "LITELLM_PRISMA_MIGRATE_DEPLOY_TIMEOUT";
pub const COMMAND_TIMEOUT_VARIABLE: &str = "LITELLM_PRISMA_COMMAND_TIMEOUT";
pub const LOCK_TIMEOUT_VARIABLE: &str = "LITELLM_MIGRATION_LOCK_TIMEOUT";
pub const DATA_CHECK_TIMEOUT_VARIABLE: &str = "LITELLM_MIGRATION_DATA_CHECK_TIMEOUT";

const DEFAULT_DEPLOY: Duration = Duration::from_secs(600);
const DEFAULT_COMMAND: Duration = Duration::from_secs(60);
const DEFAULT_LOCK: Duration = Duration::from_secs(600);
const DEFAULT_DATA_CHECK: Duration = Duration::from_secs(600);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timeouts {
    /// One deploy, however many migrations are pending.
    pub deploy: Duration,
    /// Waiting for another migration to release the lock.
    pub lock: Duration,
    /// One diagnostic scan after a request-log index build fails.
    pub data_check: Duration,
    /// One REPLICA IDENTITY FULL statement.
    pub replica_identity: Duration,
}

impl Timeouts {
    /// Without its own variable, the deploy keeps a per-command budget raised above its default, as deployments
    /// that raised it to survive a long deploy expect.
    pub fn from_env(environment: &dyn Lookup) -> Self {
        let read = |name: &str, default| seconds(environment, name, default);
        let command = read(COMMAND_TIMEOUT_VARIABLE, DEFAULT_COMMAND);
        let deploy = match environment.get(DEPLOY_TIMEOUT_VARIABLE) {
            Some(_) => read(DEPLOY_TIMEOUT_VARIABLE, DEFAULT_DEPLOY),
            None => DEFAULT_DEPLOY.max(command),
        };
        Self {
            deploy,
            lock: read(LOCK_TIMEOUT_VARIABLE, DEFAULT_LOCK),
            data_check: read(DATA_CHECK_TIMEOUT_VARIABLE, DEFAULT_DATA_CHECK),
            replica_identity: command,
        }
    }
}

fn seconds(environment: &dyn Lookup, name: &str, default: Duration) -> Duration {
    let Some(raw) = environment.get(name) else {
        return default;
    };
    let parsed = raw
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|seconds| *seconds > 0.0)
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok());
    parsed.unwrap_or_else(|| {
        tracing::warn!(
            "{name}={raw:?} is not a positive number of seconds, using the default {}s",
            default.as_secs()
        );
        default
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn timeouts(pairs: &[(&str, &str)]) -> Timeouts {
        Timeouts::from_env(&|name: &str| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        })
    }

    #[rstest]
    fn unset_variables_give_the_defaults() {
        assert_eq!(
            timeouts(&[]),
            Timeouts {
                deploy: DEFAULT_DEPLOY,
                lock: DEFAULT_LOCK,
                data_check: DEFAULT_DATA_CHECK,
                replica_identity: DEFAULT_COMMAND,
            }
        );
    }

    #[rstest]
    fn each_variable_sets_its_own_budget() {
        let read = timeouts(&[
            (DEPLOY_TIMEOUT_VARIABLE, "1200"),
            (COMMAND_TIMEOUT_VARIABLE, "12"),
            (LOCK_TIMEOUT_VARIABLE, "3.5"),
            (DATA_CHECK_TIMEOUT_VARIABLE, " 90 "),
        ]);
        assert_eq!(
            read,
            Timeouts {
                deploy: Duration::from_secs(1200),
                lock: Duration::from_millis(3500),
                data_check: Duration::from_secs(90),
                replica_identity: Duration::from_secs(12),
            }
        );
    }

    #[rstest]
    #[case::raised_command_budget_carries_over("900", None, 900)]
    #[case::lowered_command_budget_does_not("12", None, 600)]
    #[case::override_wins_upward("900", Some("1200"), 1200)]
    #[case::override_wins_downward("900", Some("300"), 300)]
    #[case::unusable_override_ignores_the_command_budget("900", Some("0"), 600)]
    fn the_deploy_budget_keeps_a_raised_command_budget(
        #[case] command: &str,
        #[case] deploy: Option<&str>,
        #[case] expected: u64,
    ) {
        let pairs: Vec<(&str, &str)> = [(COMMAND_TIMEOUT_VARIABLE, command)]
            .into_iter()
            .chain(deploy.map(|deploy| (DEPLOY_TIMEOUT_VARIABLE, deploy)))
            .collect();
        assert_eq!(timeouts(&pairs).deploy, Duration::from_secs(expected));
    }

    #[rstest]
    fn an_unusable_value_falls_back_to_the_default(
        #[values("", "0", "-5", "not-a-number", "nan", "inf", "-inf", "1e400", "1e300")] raw: &str,
        #[values(
            LOCK_TIMEOUT_VARIABLE,
            DATA_CHECK_TIMEOUT_VARIABLE,
            DEPLOY_TIMEOUT_VARIABLE,
            COMMAND_TIMEOUT_VARIABLE
        )]
        name: &str,
    ) {
        assert_eq!(timeouts(&[(name, raw)]), timeouts(&[]));
    }
}
