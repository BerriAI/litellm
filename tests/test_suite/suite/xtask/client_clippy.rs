use litellm_test_suite::workspace_root;

const TLS_REASON: &str = "TLS verification must stay on";

fn disallowed_methods(rel: &str) -> Vec<(String, String)> {
    let text = std::fs::read_to_string(workspace_root().join(rel)).unwrap();
    let value: toml::Value = toml::from_str(&text).unwrap();
    value["disallowed-methods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            (
                entry["path"].as_str().unwrap().to_owned(),
                entry["reason"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

// A crate level clippy.toml replaces the root one entirely, so the TLS bans have to be repeated
// in it: this test fails when one is dropped or reworded.
#[test]
fn tls_bans_survive_the_crate_override() {
    let root = disallowed_methods("clippy.toml");
    let client = disallowed_methods("crates/client/clippy.toml");
    let tls: Vec<&(String, String)> = root
        .iter()
        .filter(|(_, r)| r.contains(TLS_REASON))
        .collect();
    assert!(tls.len() >= 3, "the root config lost its TLS bans");
    for entry in tls {
        assert!(
            client.contains(entry),
            "crates/client/clippy.toml lost `{}`",
            entry.0
        );
    }
}

#[test]
fn client_config_lifts_only_the_client_construction_bans() {
    let client = disallowed_methods("crates/client/clippy.toml");
    for lifted in ["reqwest::Client::new", "reqwest::Client::builder"] {
        assert!(!client.iter().any(|(path, _)| path == lifted));
    }
    let text = std::fs::read_to_string(workspace_root().join("crates/client/clippy.toml")).unwrap();
    let value: toml::Value = toml::from_str(&text).unwrap();
    assert!(value.get("disallowed-types").is_none());
}
