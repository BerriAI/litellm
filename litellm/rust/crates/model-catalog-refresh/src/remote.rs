use litellm_secret_value::SecretValue;
use url::Url;

/// Whether a host looks for a cost map beyond the bundled one
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Remote {
    /// The host serves the bundled document and never fetches
    Off,
    At(SecretValue),
}

/// Whether `url` names a local file, which needs no network
pub fn names_a_local_file(url: &str) -> bool {
    Url::parse(url).is_ok_and(|parsed| parsed.scheme() == "file")
}

impl Remote {
    /// The local override turns the remote document off. Offline mode does too, unless the URL names a local file
    pub fn new(url: SecretValue, local_only: bool, offline: bool) -> Self {
        match local_only || (offline && !names_a_local_file(url.expose())) {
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
    #[case::another_host("file://tmp/cost.json")]
    #[case::relative("file:cost.json")]
    #[case::upper_case_scheme("FILE:///srv/prices/cost.json")]
    fn offline_mode_keeps_any_file_url_so_a_bad_one_fails_with_its_reason(#[case] url: &str) {
        assert_eq!(Remote::new(url.into(), false, true), Remote::At(url.into()));
    }

    #[rstest]
    fn the_url_stays_out_of_debug_output() {
        assert_eq!(
            format!("{:?}", Remote::new(URL.into(), false, false)),
            "At(SecretValue([REDACTED]))"
        );
    }
}
