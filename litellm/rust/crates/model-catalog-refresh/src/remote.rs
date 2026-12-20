use litellm_secret_value::SecretValue;

use crate::Location;

/// Whether a host looks for a cost map beyond the bundled one
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Remote {
    /// The host serves the bundled document and never fetches
    Off,
    At(SecretValue),
}

impl Remote {
    /// The local override turns the remote document off. Offline mode does too, unless the URL names a local file,
    /// which needs no network
    pub fn new(url: SecretValue, local_only: bool, offline: bool) -> Self {
        let local_file = matches!(Location::parse(url.expose()), Ok(Location::File(_)));
        match local_only || (offline && !local_file) {
            true => Self::Off,
            false => Self::At(url),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const URL: &str = "https://user:credential-value@example.com/cost.json";

    #[rstest]
    #[case::remote(false, false, Remote::At(URL.into()))]
    #[case::local_override(true, false, Remote::Off)]
    #[case::offline(false, true, Remote::Off)]
    #[case::both(true, true, Remote::Off)]
    fn the_local_override_and_offline_mode_each_turn_the_remote_document_off(
        #[case] local_only: bool,
        #[case] offline: bool,
        #[case] remote: Remote,
    ) {
        assert_eq!(Remote::new(URL.into(), local_only, offline), remote);
    }

    const FILE: &str = "file:///srv/prices/cost.json";

    #[rstest]
    #[case::remote(false, false, Remote::At(FILE.into()))]
    #[case::local_override(true, false, Remote::Off)]
    #[case::offline(false, true, Remote::At(FILE.into()))]
    #[case::both(true, true, Remote::Off)]
    fn offline_mode_keeps_a_local_file_and_the_local_override_still_turns_it_off(
        #[case] local_only: bool,
        #[case] offline: bool,
        #[case] remote: Remote,
    ) {
        assert_eq!(Remote::new(FILE.into(), local_only, offline), remote);
    }

    #[rstest]
    fn the_url_stays_out_of_debug_output() {
        assert_eq!(
            format!("{:?}", Remote::new(URL.into(), false, false)),
            "At(SecretValue([REDACTED]))"
        );
    }
}
