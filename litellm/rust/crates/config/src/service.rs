//! `services`: the APIs an agent session reaches through LiteLLM, which adds the key on the way.
//! The proxy checks each entry when it starts, in `litellm/types/proxy/services.py`. Here a service
//! is what was written, with the proxy's defaults.

use litellm_python_compat::flags::lax_bool;
use litellm_secret_value::SecretValue;
use serde::{Deserialize, Deserializer, de::Error};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Service {
    #[serde(default, rename = "type")]
    pub kind: ServiceKind,
    pub name: String,
    pub url: SecretValue,
    #[serde(default)]
    pub extra_hosts: Box<[String]>,
    #[serde(default = "read_only")]
    pub allow: Box<[ServiceRule]>,
    #[serde(default)]
    pub source: KeySource,
    pub auth: Box<[Placement]>,
    #[serde(default)]
    pub how_to_use: String,
    #[serde(default = "enabled", deserialize_with = "flag")]
    pub enabled: bool,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ServiceKind {
    #[default]
    Http,
}

/// Where the key is.
#[derive(
    Clone, Debug, Default, strum::EnumString, serde_with::DeserializeFromStr, PartialEq, Eq,
)]
pub enum KeySource {
    /// One everyone shares, in the proxy's own secret manager.
    #[default]
    #[strum(serialize = "default")]
    Default,
    /// Each person connects theirs.
    #[strum(serialize = "user")]
    User,
    /// One everyone shares, in the entry of `secret_managers` with this name.
    #[strum(default)]
    Named(String),
}

/// Requests a session may send. `*` stands for one path segment, or for everything below when it
/// comes last.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ServiceRule {
    pub methods: Box<[ServiceMethod]>,
    pub paths: Box<[String]>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum ServiceMethod {
    Get,
    Head,
    Post,
    Put,
    Patch,
    Delete,
    Options,
}

/// Where a key goes in a request. `ref` names the secret that holds it, and is left out when each
/// person connects their own.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(tag = "in", rename_all = "snake_case", deny_unknown_fields)]
pub enum Placement {
    Header {
        name: String,
        /// Written before the key with a space, like `Bearer`.
        prefix: Option<String>,
        r#ref: Option<String>,
    },
    /// Without a `username` the secret is `user:password`, or a user name with no password.
    Basic {
        username: Option<String>,
        r#ref: Option<String>,
    },
    Query {
        name: String,
        r#ref: Option<String>,
    },
}

fn read_only() -> Box<[ServiceRule]> {
    Box::new([ServiceRule {
        methods: Box::new([ServiceMethod::Get, ServiceMethod::Head]),
        paths: Box::new(["/*".to_owned()]),
    }])
}

const fn enabled() -> bool {
    true
}

/// A flag by the one flag rule, where a word that is no flag is an error, so a service meant to be
/// off is never read as on.
fn flag<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    lax_bool(&litellm_python_compat::Value::deserialize(deserializer)?)
        .ok_or_else(|| D::Error::custom("enabled is not a flag"))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::{Config, Error};

    fn service(fields: &str) -> Result<Service, Error> {
        let yaml = format!(
            "services: [{{name: stripe, url: 'https://api.stripe.com', \
             auth: [{{in: header, name: Authorization, prefix: Bearer, ref: agent/stripe}}], {fields}}}]"
        );
        Config::from_yaml(&yaml).map(|config| config.services[0].clone())
    }

    fn placed(placement: &str) -> Result<Box<[Placement]>, Error> {
        let yaml =
            format!("services: [{{name: a, url: 'https://a.example.com', auth: [{placement}]}}]");
        Config::from_yaml(&yaml).map(|config| config.services[0].auth.clone())
    }

    #[rstest]
    fn a_service_that_leaves_the_rest_out_is_on_and_read_only() {
        let service = service("").unwrap();
        assert_eq!(service.name, "stripe");
        assert_eq!(service.url.expose(), "https://api.stripe.com");
        assert_eq!(service.kind, ServiceKind::Http);
        assert_eq!(service.source, KeySource::Default);
        assert!(service.enabled);
        assert_eq!(
            *service.allow,
            [ServiceRule {
                methods: Box::new([ServiceMethod::Get, ServiceMethod::Head]),
                paths: Box::new(["/*".to_owned()]),
            }]
        );
        assert_eq!(
            *service.auth,
            [Placement::Header {
                name: "Authorization".to_owned(),
                prefix: Some("Bearer".to_owned()),
                r#ref: Some("agent/stripe".to_owned()),
            }]
        );
    }

    #[rstest]
    fn a_written_rule_replaces_the_read_only_one() {
        let service = service(
            "type: http, source: default, how_to_use: Ask first, extra_hosts: [files.stripe.com], \
             allow: [{methods: [POST, DELETE], paths: [/v1/refunds]}]",
        )
        .unwrap();
        assert_eq!(service.how_to_use, "Ask first");
        assert_eq!(*service.extra_hosts, ["files.stripe.com"]);
        assert_eq!(
            *service.allow,
            [ServiceRule {
                methods: Box::new([ServiceMethod::Post, ServiceMethod::Delete]),
                paths: Box::new(["/v1/refunds".to_owned()]),
            }]
        );
    }

    #[rstest]
    #[case::basic(
        "{in: basic, username: api, ref: agent/key}",
        Placement::Basic { username: Some("api".to_owned()), r#ref: Some("agent/key".to_owned()) }
    )]
    #[case::basic_with_the_name_in_the_secret(
        "{in: basic, ref: agent/key}",
        Placement::Basic { username: None, r#ref: Some("agent/key".to_owned()) }
    )]
    #[case::query(
        "{in: query, name: api_key, ref: agent/key}",
        Placement::Query { name: "api_key".to_owned(), r#ref: Some("agent/key".to_owned()) }
    )]
    fn a_key_goes_where_the_config_says(#[case] written: &str, #[case] expected: Placement) {
        assert_eq!(*placed(written).unwrap(), [expected]);
    }

    #[rstest]
    fn a_key_each_person_connects_names_no_secret() {
        let yaml = "services: [{name: a, url: 'https://a.example.com', source: user, \
                    auth: [{in: header, name: X-Key}]}]";
        let service = Config::from_yaml(yaml).unwrap().services[0].clone();
        assert_eq!(service.source, KeySource::User);
        assert_eq!(
            *service.auth,
            [Placement::Header {
                name: "X-Key".to_owned(),
                prefix: None,
                r#ref: None,
            }]
        );
    }

    #[rstest]
    #[case::the_proxys_own("default", KeySource::Default)]
    #[case::each_persons("user", KeySource::User)]
    #[case::a_named_one("team-vault", KeySource::Named("team-vault".to_owned()))]
    fn a_source_is_reserved_or_the_name_of_a_manager(
        #[case] written: &str,
        #[case] expected: KeySource,
    ) {
        assert_eq!(
            service(&format!("source: {written}")).unwrap().source,
            expected
        );
    }

    #[rstest]
    #[case::off("false", false)]
    #[case::off_as_text("'off'", false)]
    #[case::on_as_text("'yes'", true)]
    fn a_service_is_turned_off_by_the_one_flag_rule(#[case] written: &str, #[case] on: bool) {
        assert_eq!(service(&format!("enabled: {written}")).unwrap().enabled, on);
    }

    #[rstest]
    #[case::a_flag_that_is_no_flag("enabled: later")]
    #[case::a_misspelled_key("alow: []")]
    #[case::a_misspelled_key_in_a_rule("allow: [{methods: [GET], paths: [/a], aproval: required}]")]
    #[case::an_unknown_method("allow: [{methods: [FETCH], paths: [/a]}]")]
    #[case::an_unknown_type("type: ftp")]
    fn a_mistake_that_would_loosen_a_service_is_refused(#[case] fields: &str) {
        assert!(service(fields).is_err());
    }

    #[rstest]
    #[case::an_unknown_place("{in: cookie, name: a, ref: b}")]
    #[case::a_header_without_a_name("{in: header, ref: b}")]
    fn a_key_without_a_known_place_is_refused(#[case] written: &str) {
        assert!(placed(written).is_err());
    }
}
