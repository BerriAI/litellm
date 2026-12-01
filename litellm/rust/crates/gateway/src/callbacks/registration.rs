//! What the gateway knows of each config callback it has a Rust build of: every way a config
//! spells it and whether that spelling is served here or by Python, the facts of the host its log
//! reads, and how it batches. `admit` reads this one table, so a callback is named in no check.

use std::{path::Path, time::Duration};

use litellm_callbacks_model_capacity::NAME as MODEL_CAPACITY;
use litellm_callbacks_s3_log::NAME as S3_LOG;
use litellm_config::{Config, Environment, Value};

use super::prometheus::NAME as PROMETHEUS_NAME;
use strum::{IntoStaticStr, VariantArray};

/// The `litellm_settings` list a callback is named in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, IntoStaticStr, VariantArray)]
pub enum List {
    #[strum(serialize = "callbacks")]
    Callbacks,
    #[strum(serialize = "success_callback")]
    SuccessCallback,
    #[strum(serialize = "failure_callback")]
    FailureCallback,
}

impl List {
    fn of(self, config: &Config) -> impl Iterator<Item = &Value> {
        let settings = &config.litellm_settings;
        match self {
            Self::Callbacks => &settings.callbacks,
            Self::SuccessCallback => &settings.success_callback,
            Self::FailureCallback => &settings.failure_callback,
        }
        .iter()
        .flatten()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Serving {
    Rust,
    /// Python runs the callback differently under this spelling, so the config goes to Python.
    Python,
}

/// One way a config names a callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spelling {
    pub list: List,
    pub name: &'static str,
    pub serving: Serving,
}

impl Spelling {
    fn is(&self, list: List, written: &Value) -> bool {
        self.list == list && written.as_str() == Some(self.name)
    }

    /// As the config spells it.
    fn path(&self) -> Box<str> {
        format!("litellm_settings.{}.{}", <&str>::from(self.list), self.name).into()
    }
}

/// Something of the host a callback's log is only right with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostFact {
    /// The client address the operator trusts, which Python's server resolves from
    /// `x-forwarded-for` and the gateway is not told.
    TrustedClientAddress,
    /// The headers a stored MCP server forwards upstream, which Python drops from every logged
    /// copy of a request's headers.
    McpHeaderNames,
}

/// How a callback that queues what it logs is flushed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batching {
    pub every: Duration,
    /// How long a sink a reload replaced is given to empty its queue.
    pub drain_within: Duration,
}

pub struct Registration {
    pub spellings: &'static [Spelling],
    pub reads: &'static [HostFact],
    pub batching: Option<Batching>,
}

impl Registration {
    /// How often `config` names this callback under a spelling served here.
    pub(crate) fn named(&self, config: &Config) -> usize {
        self.spellings
            .iter()
            .filter(|spelling| spelling.serving == Serving::Rust)
            .map(|spelling| {
                spelling
                    .list
                    .of(config)
                    .filter(|written| spelling.is(spelling.list, written))
                    .count()
            })
            .sum()
    }
}

pub(crate) const MODEL_CAPACITY_SPELLINGS: &[Spelling] = &[Spelling {
    list: List::Callbacks,
    name: MODEL_CAPACITY,
    serving: Serving::Rust,
}];

/// `success_callback: [s3_v2]` logs no failure, and `s3` is the older boto3 logger with its own
/// object layout, so only `callbacks: [s3_v2]` is the sink built here.
pub(crate) const S3_LOG_SPELLINGS: &[Spelling] = &[
    Spelling {
        list: List::Callbacks,
        name: S3_LOG,
        serving: Serving::Rust,
    },
    Spelling {
        list: List::SuccessCallback,
        name: S3_LOG,
        serving: Serving::Python,
    },
    Spelling {
        list: List::Callbacks,
        name: "s3",
        serving: Serving::Python,
    },
];

/// `callbacks: [prometheus]` is the logger built here. Listed as a success or failure callback it
/// logs only those, which Python runs.
pub(crate) const PROMETHEUS_SPELLINGS: &[Spelling] = &[
    Spelling {
        list: List::Callbacks,
        name: PROMETHEUS_NAME,
        serving: Serving::Rust,
    },
    Spelling {
        list: List::SuccessCallback,
        name: PROMETHEUS_NAME,
        serving: Serving::Python,
    },
    Spelling {
        list: List::FailureCallback,
        name: PROMETHEUS_NAME,
        serving: Serving::Python,
    },
];

pub(crate) const STANDARD_LOG_READS: &[HostFact] =
    &[HostFact::TrustedClientAddress, HostFact::McpHeaderNames];

/// The Prometheus logger reads no fact of the host: its `client_ip` is the
/// `requester_ip_address` the proxy stamps, which is the TCP peer unless `use_x_forwarded_for` is
/// on, so a request that sends `x-forwarded-for` is admitted with it as without it.
pub(crate) const PROMETHEUS: Registration = Registration {
    spellings: PROMETHEUS_SPELLINGS,
    reads: &[],
    batching: None,
};

/// Every config callback the gateway has a build of. Batching is left out, since `admit` reads
/// only the names and the facts, and each callback's own module adds it where it builds the sink.
const TABLE: &[Registration] = &[
    Registration {
        spellings: MODEL_CAPACITY_SPELLINGS,
        reads: &[],
        batching: None,
    },
    Registration {
        spellings: S3_LOG_SPELLINGS,
        reads: STANDARD_LOG_READS,
        batching: None,
    },
    PROMETHEUS,
];

fn spelling(list: List, written: &Value) -> Option<&'static Spelling> {
    TABLE
        .iter()
        .flat_map(|registration| registration.spellings)
        .find(|spelling| spelling.is(list, written))
}

pub(crate) fn python_success_logger(config: &Config) -> Option<(&str, &Path)> {
    if !cfg!(feature = "python-logger") {
        return None;
    }
    let [entry] = config.litellm_settings.success_callback.as_deref()? else {
        return None;
    };
    Some((
        entry.as_str()?,
        config.success_callback_config_file.as_deref()?,
    ))
}

/// What `config` names that the gateway does not serve, each as the config spells it: a spelling
/// the table leaves to Python by its own name, and anything the table does not hold by its list.
pub(crate) fn unserved(config: &Config) -> impl Iterator<Item = Box<str>> + '_ {
    let embedded = python_success_logger(config).is_some();
    List::VARIANTS
        .iter()
        .copied()
        .filter(move |list| *list != List::SuccessCallback || !embedded)
        .flat_map(move |list| {
            list.of(config)
                .filter_map(move |written| match spelling(list, written) {
                    Some(spelling) if spelling.serving == Serving::Rust => None,
                    Some(spelling) => Some(spelling.path()),
                    None => Some(format!("litellm_settings.{}", <&str>::from(list)).into()),
                })
        })
}

/// Whether a callback `config` names, and the gateway serves, reads `fact`.
pub(crate) fn reads(config: &Config, fact: HostFact) -> bool {
    (python_success_logger(config).is_some() && STANDARD_LOG_READS.contains(&fact))
        || TABLE.iter().any(|registration| {
            registration.reads.contains(&fact) && registration.named(config) > 0
        })
}

const MCP_CLIENT_SIDE_AUTH_HEADER_VARIABLE: &str = "LITELLM_MCP_CLIENT_SIDE_AUTH_HEADER_NAME";

pub(crate) fn renamed_mcp_header(config: &Config, environment: &Environment) -> Option<Box<str>> {
    (environment
        .litellm_mcp_client_side_auth_header_name
        .as_deref()
        .is_some_and(|name| !name.is_empty())
        && reads(config, HostFact::McpHeaderNames))
    .then(|| MCP_CLIENT_SIDE_AUTH_HEADER_VARIABLE.into())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn config(litellm_settings: &str) -> Config {
        Config::from_yaml(&format!(
            "model_list: []\nlitellm_settings:\n{litellm_settings}"
        ))
        .unwrap()
    }

    #[rstest]
    #[case::the_sink_built_here("  callbacks: [s3_v2]\n", &[])]
    #[case::beside_the_dynamic_rate_limiter("  callbacks: [dynamic_rate_limiter_v3, s3_v2]\n", &[])]
    #[case::success_only("  success_callback: [s3_v2]\n", &["litellm_settings.success_callback.s3_v2"])]
    #[case::the_boto3_logger("  callbacks: [s3]\n", &["litellm_settings.callbacks.s3"])]
    #[case::one_the_table_does_not_hold("  callbacks: [langfuse]\n", &["litellm_settings.callbacks"])]
    #[case::a_failure_callback("  failure_callback: [s3_v2]\n", &["litellm_settings.failure_callback"])]
    #[case::the_metrics_logger("  callbacks: [prometheus]\n", &[])]
    #[case::the_metrics_logger_as_a_success_callback("  success_callback: [prometheus]\n", &["litellm_settings.success_callback.prometheus"])]
    fn every_spelling_is_served_here_or_named(
        #[case] litellm_settings: &str,
        #[case] refused: &[&str],
    ) {
        let unserved: Vec<Box<str>> = unserved(&config(litellm_settings)).collect();
        assert_eq!(
            unserved.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
            refused
        );
    }

    #[rstest]
    #[case::the_sink_built_here("  callbacks: [s3_v2]\n", true)]
    #[case::a_spelling_python_serves("  success_callback: [s3_v2]\n", false)]
    #[case::a_callback_that_logs_no_headers("  callbacks: [dynamic_rate_limiter_v3]\n", false)]
    fn only_a_callback_served_here_reads_a_fact(
        #[case] litellm_settings: &str,
        #[case] expected: bool,
    ) {
        let config = config(litellm_settings);
        assert_eq!(reads(&config, HostFact::McpHeaderNames), expected);
        assert_eq!(reads(&config, HostFact::TrustedClientAddress), expected);
    }

    #[rstest]
    #[case::the_metrics_logger("  callbacks: [prometheus]\n", 1)]
    #[case::the_metrics_logger_as_a_success_callback("  success_callback: [prometheus]\n", 0)]
    #[case::another_logger("  callbacks: [s3_v2]\n", 0)]
    fn the_metrics_logger_is_registered_only_under_the_spelling_served_here(
        #[case] litellm_settings: &str,
        #[case] expected: usize,
    ) {
        assert_eq!(PROMETHEUS.named(&config(litellm_settings)), expected);
    }

    #[rstest]
    fn the_metrics_logger_reads_no_trusted_client_address() {
        assert!(!reads(
            &config("  callbacks: [prometheus]\n"),
            HostFact::TrustedClientAddress
        ));
    }

    #[rstest]
    #[case::renamed(Some("x-upstream-auth"), Some(MCP_CLIENT_SIDE_AUTH_HEADER_VARIABLE))]
    #[case::set_empty(Some(""), None)]
    #[case::unset(None, None)]
    fn a_renamed_mcp_credential_header_sends_s3_v2_to_python(
        #[case] header_name: Option<&str>,
        #[case] named: Option<&str>,
    ) {
        let environment = Environment {
            litellm_mcp_client_side_auth_header_name: header_name.map(str::to_owned),
            ..Environment::default()
        };
        assert_eq!(
            renamed_mcp_header(&config("  callbacks: [s3_v2]\n"), &environment).as_deref(),
            named
        );
    }
}
