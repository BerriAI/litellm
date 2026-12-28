//! `secret_managers`: managers with a name, beside the one `general_settings.key_management_system`
//! sets for the whole proxy. The proxy checks each entry when it starts, in
//! `litellm/types/secret_managers/named.py`.

use std::collections::BTreeMap;

use litellm_secret_value::SecretValue;
use litellm_secrets_types::{KeyManagementSettings, KeyManagementSystem};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedSecretManager {
    /// What a service writes as its `source`.
    pub name: String,
    pub key_management_system: KeyManagementSystem,
    #[serde(default)]
    pub key_management_settings: KeyManagementSettings,
    /// Values for the environment variables this kind of manager is set up with. When there are
    /// any, the ones of the process are not used, so no login goes to the wrong manager.
    #[serde(default)]
    pub environment: BTreeMap<String, SecretValue>,
    /// How the name of a secret a service reads from here has to start.
    pub prefixes: Box<[String]>,
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::{Config, Error};

    fn managers(entries: &str) -> Result<Box<[NamedSecretManager]>, Error> {
        Config::from_yaml(&format!("secret_managers: [{entries}]"))
            .map(|config| config.secret_managers)
    }

    #[rstest]
    fn two_managers_of_one_kind_keep_their_own_login() {
        let managers = managers(
            "{name: team-a, key_management_system: hashicorp_vault, prefixes: [a/], \
              environment: {HCP_VAULT_ADDR: 'https://a.example.com', HCP_VAULT_TOKEN: private-a}}, \
             {name: team-b, key_management_system: hashicorp_vault, prefixes: [b/, shared/], \
              environment: {HCP_VAULT_ADDR: 'https://b.example.com', HCP_VAULT_TOKEN: private-b}}",
        )
        .unwrap();
        let [a, b] = &*managers else {
            panic!("expected two managers")
        };
        assert_eq!((a.name.as_str(), b.name.as_str()), ("team-a", "team-b"));
        assert_eq!(a.key_management_system, KeyManagementSystem::HashicorpVault);
        assert_eq!(a.environment["HCP_VAULT_TOKEN"].expose(), "private-a");
        assert_eq!(b.environment["HCP_VAULT_TOKEN"].expose(), "private-b");
        assert_eq!(*b.prefixes, ["b/", "shared/"]);
        assert!(!format!("{managers:?}").contains("private-"));
    }

    #[rstest]
    fn a_manager_takes_the_settings_of_the_proxys_own_one() {
        let managers = managers(
            "{name: eu, key_management_system: aws_secret_manager, prefixes: [a/], \
              key_management_settings: {aws_region_name: eu-west-1, primary_secret_name: all}}, \
             {name: ops, key_management_system: onepassword_connect, prefixes: [ops/]}, \
             {name: kms, key_management_system: google_kms, prefixes: [KEY_], \
              key_management_settings: {google_kms_resource_name: projects/p/key}}",
        )
        .unwrap();
        let [eu, ops, kms] = &*managers else {
            panic!("expected three managers")
        };
        assert_eq!(
            eu.key_management_settings,
            KeyManagementSettings {
                aws_region_name: Some("eu-west-1".to_owned()),
                primary_secret_name: Some("all".to_owned()),
                ..KeyManagementSettings::default()
            }
        );
        assert_eq!(
            ops.key_management_system,
            KeyManagementSystem::OnepasswordConnect
        );
        assert_eq!(
            ops.key_management_settings,
            KeyManagementSettings::default()
        );
        assert!(ops.environment.is_empty());
        assert_eq!(
            kms.key_management_settings
                .google_kms_resource_name
                .as_deref(),
            Some("projects/p/key")
        );
    }

    #[rstest]
    #[case::no_prefixes("{name: a, key_management_system: cyberark}")]
    #[case::an_unknown_kind("{name: a, key_management_system: safe, prefixes: [a/]}")]
    #[case::a_misspelled_key(
        "{name: a, key_management_system: cyberark, prefixes: [a/], enviroment: {}}"
    )]
    #[case::no_name("{key_management_system: cyberark, prefixes: [a/]}")]
    fn a_manager_without_its_kind_name_or_prefixes_is_refused(#[case] entry: &str) {
        assert!(managers(entry).is_err());
    }
}
