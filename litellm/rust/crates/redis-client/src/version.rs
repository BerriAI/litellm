use std::fmt;

use redis::Value;
use semver::Version;

/// The Redis version a server reports as `redis_version`, which on Valkey is the Redis version it is
/// compatible with.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ServerVersion(Version);

impl ServerVersion {
    pub const fn new(major: u64, minor: u64, patch: u64) -> Self {
        Self(Version::new(major, minor, patch))
    }

    pub fn version(&self) -> &Version {
        &self.0
    }

    pub(crate) fn supports(&self, feature: Feature) -> bool {
        *self >= feature.since()
    }

    /// The lowest version in an `INFO server` reply, which is one server's text or, on a cluster,
    /// each master's text under its address. None when a node reports no version this reads, since
    /// a command has to work on whichever node owns its key.
    pub(crate) fn min_reported(reply: &Value) -> Option<Self> {
        match reply {
            Value::BulkString(info) => std::str::from_utf8(info)
                .ok()?
                .lines()
                .find_map(|line| line.strip_prefix("redis_version:"))
                .and_then(Self::parse),
            Value::Map(nodes) => nodes
                .iter()
                .map(|(_, info)| Self::min_reported(info))
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .min(),
            _ => None,
        }
    }

    /// `Version::parse` wants all three parts, and `_parse_redis_major_version` also reads `"7.0"`
    /// and `"7"`, so the missing ones are zero. A release candidate is the release it leads to,
    /// where semver would order `7.0.0-rc1` below `7.0.0`.
    fn parse(reported: &str) -> Option<Self> {
        let reported = reported.trim();
        let padded = match reported.matches('.').count() {
            0 => format!("{reported}.0.0"),
            1 => format!("{reported}.0"),
            _ => reported.to_owned(),
        };
        let version = Version::parse(&padded).ok()?;
        Some(Self::new(version.major, version.minor, version.patch))
    }
}

/// What a server does only from some version on. Every branch on the server's version names one,
/// so this is the list of what the Rust stack sends differently to an older server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    /// `LPOP key count`. Redis has it from 6.2, and `RedisCache` sends it from major version 7.
    CountedListPop,
}

impl Feature {
    const fn since(self) -> ServerVersion {
        match self {
            Self::CountedListPop => ServerVersion::new(7, 0, 0),
        }
    }
}

impl fmt::Display for ServerVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use redis::Value;
    use rstest::rstest;

    use super::{Feature, ServerVersion};

    fn info(version: &str) -> Value {
        Value::BulkString(
            format!("# Server\r\nredis_version:{version}\r\nredis_mode:standalone\r\n")
                .into_bytes(),
        )
    }

    fn node(address: &str, reply: Value) -> (Value, Value) {
        (Value::BulkString(address.as_bytes().to_vec()), reply)
    }

    #[rstest]
    #[case::a_full_version("7.2.4", Some(ServerVersion::new(7, 2, 4)))]
    #[case::two_digit_parts("8.10.3", Some(ServerVersion::new(8, 10, 3)))]
    #[case::a_float("7.0", Some(ServerVersion::new(7, 0, 0)))]
    #[case::a_major_alone("6", Some(ServerVersion::new(6, 0, 0)))]
    #[case::padded(" 7.0.0 ", Some(ServerVersion::new(7, 0, 0)))]
    #[case::a_release_candidate("7.0.0-rc1", Some(ServerVersion::new(7, 0, 0)))]
    #[case::a_prefixed_version("v7.0.0", None)]
    #[case::a_word("latest", None)]
    #[case::empty("", None)]
    fn a_reported_version_reads_as_python_reads_its_major(
        #[case] reported: &str,
        #[case] expected: Option<ServerVersion>,
    ) {
        assert_eq!(ServerVersion::min_reported(&info(reported)), expected);
    }

    #[rstest]
    #[case::the_last_line_before_seven(ServerVersion::new(6, 2, 14), false)]
    #[case::the_first_seven(ServerVersion::new(7, 0, 0), true)]
    #[case::a_later_major(ServerVersion::new(8, 1, 4), true)]
    fn a_list_is_popped_by_count_from_major_version_seven(
        #[case] server: ServerVersion,
        #[case] supported: bool,
    ) {
        assert_eq!(server.supports(Feature::CountedListPop), supported);
    }

    #[rstest]
    fn a_cluster_runs_the_lowest_version_among_its_masters() {
        let reply = Value::Map(vec![
            node("a:7000", info("7.2.4")),
            node("b:7001", info("6.2.14")),
            node("c:7002", info("7.0.0")),
        ]);

        assert_eq!(
            ServerVersion::min_reported(&reply),
            Some(ServerVersion::new(6, 2, 14))
        );
    }

    #[rstest]
    #[case::a_node_that_refused(
        redis::parse_redis_value(b"-NOPERM this user has no permissions to run the 'info' command\r\n").unwrap()
    )]
    #[case::a_node_without_a_version(Value::BulkString(b"# Server\r\nredis_mode:cluster\r\n".to_vec()))]
    fn a_cluster_with_a_node_that_reports_no_version_reports_none(#[case] silent: Value) {
        let reply = Value::Map(vec![node("a:7000", info("7.2.4")), node("b:7001", silent)]);

        assert_eq!(ServerVersion::min_reported(&reply), None);
    }
}
