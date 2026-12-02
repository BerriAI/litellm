//! `[compression]` and `[code_exec]` (design §8.23.4, §8.23.6, §8.23.10): offline checks through
//! `check-config`. A plugin that is on must have what it needs; a value out of range names its
//! key and nothing else.

use serial_test::serial;

use super::config::check_config;
use super::{Fixture, set};

fn config_with(fx: &Fixture, settings: &[(&str, toml::Value)]) -> String {
    let mut config = fx.config();
    for (key, value) in settings {
        set(&mut config, key, value.clone());
    }
    toml::to_string(&config).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn compression_on_is_accepted_and_its_values_are_checked() {
    let fx = Fixture::new("server_compression_check");
    let (code, stderr) = check_config(
        "server_compression_on",
        &config_with(&fx, &[("compression.enabled", true.into())]),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let cases: [(&str, toml::Value); 6] = [
        ("compression.trigger_tokens", 0.into()),
        ("compression.target_tokens", 0.into()),
        ("compression.max_reruns", 0.into()),
        ("compression.originals_ttl", "0s".into()),
        ("compression.embedding_model", "".into()),
        ("compression.timeout", "never".into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_compression_range_{n}"),
            &config_with(&fx, &[(key, value)]),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("compression"), "{key}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_compression_target_over_trigger",
        &config_with(
            &fx,
            &[
                ("compression.trigger_tokens", 1000.into()),
                ("compression.target_tokens", 2000.into()),
            ],
        ),
    );
    assert_eq!(code, Some(2), "{stderr}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn code_exec_values_outside_their_range_exit_2_with_the_key_path() {
    let fx = Fixture::new("server_code_exec_check");
    let (code, stderr) = check_config(
        "server_code_exec_default",
        &config_with(&fx, &[("code_exec.max_rounds", 10.into())]),
    );
    assert_eq!(code, Some(0), "{stderr}");
    let cases: [(&str, toml::Value); 6] = [
        ("code_exec.max_rounds", 0.into()),
        ("code_exec.max_rounds", 101.into()),
        ("code_exec.round_timeout", "0s".into()),
        ("code_exec.max_files", 0.into()),
        ("code_exec.max_file_bytes", 0.into()),
        ("code_exec.backend", "".into()),
    ];
    for (n, (key, value)) in cases.into_iter().enumerate() {
        let (code, stderr) = check_config(
            &format!("server_code_exec_range_{n}"),
            &config_with(&fx, &[(key, value)]),
        );
        assert_eq!(code, Some(2), "{key}: {stderr}");
        assert!(stderr.contains("code_exec"), "{key}: {stderr}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn code_exec_plugins_need_the_runner_connection_and_a_priced_profile() {
    let fx = Fixture::new("server_code_exec_needs");
    for (n, flag) in ["code_exec.skills", "code_exec.code_interpreter"]
        .into_iter()
        .enumerate()
    {
        let (code, stderr) = check_config(
            &format!("server_code_exec_no_runner_{n}"),
            &config_with(
                &fx,
                &[
                    (flag, true.into()),
                    ("code_exec.profile", "01J00000000000000000000000".into()),
                ],
            ),
        );
        assert_eq!(code, Some(2), "{flag}: {stderr}");
        assert!(stderr.contains("code_exec"), "{flag}: {stderr}");
        assert!(stderr.contains("sandbox_client"), "{flag}: {stderr}");
    }
    let (code, stderr) = check_config(
        "server_code_exec_bad_profile",
        &config_with(&fx, &[("code_exec.profile", "not-an-id".into())]),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("code_exec.profile"), "{stderr}");
}
