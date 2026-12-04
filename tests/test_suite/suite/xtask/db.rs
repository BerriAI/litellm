use ::xtask::XtaskError;
use ::xtask::db::{DbTarget, drop, list_case_databases, reset, schema_sha256};
use litellm_infra_postgres::schema::SCHEMA_SHA256;
use litellm_test_suite::{env::TestEnv, pg::TestDb, workspace_root};
use serde_json::Value;

#[test]
fn embedded_schema_hash_matches_file() {
    assert_eq!(
        SCHEMA_SHA256,
        schema_sha256(&workspace_root()).unwrap(),
        "scripts/schema.sql changed but litellm-infra-postgres was not rebuilt"
    );
}

#[test]
fn case_databases_are_listed_only_for_their_workspace() {
    let env = TestEnv::get().unwrap();
    let db = TestDb::empty("xtask_list_case").unwrap();
    let own = format!("litellm_rust_{}_t_", env.workspace_tag);
    let listed = list_case_databases(&env.pg_admin_url, &env.workspace_tag).unwrap();
    assert!(listed.iter().any(|name| name == db.name()));
    assert!(listed.iter().all(|name| name.starts_with(&own)));
    let other_tag = if env.workspace_tag == "00000000" {
        "11111111"
    } else {
        "00000000"
    };
    let other = list_case_databases(&env.pg_admin_url, other_tag).unwrap();
    assert!(other.iter().all(|name| !name.starts_with(&own)));
}

#[test]
fn reset_refuses_foreign_database() {
    let target = DbTarget {
        admin_url: TestEnv::get().unwrap().pg_admin_url.clone(),
        name: "litellm_rust_test".into(),
    };
    assert!(matches!(
        reset(&workspace_root(), &target),
        Err(XtaskError::ForeignDatabase(name)) if name == "litellm_rust_test"
    ));
    let out = std::process::Command::new("psql")
        .args(["-Atc", "select 1", target.url().as_str()])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), "1");
}

#[test]
fn repository_has_no_migration_artifacts() {
    let root = workspace_root();
    assert!(!root.join("migrations").exists());
    let out = std::process::Command::new("cargo")
        .args(["metadata", "--format-version", "1", "--locked"])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: Value = serde_json::from_slice(&out.stdout).unwrap();
    let packages = meta["packages"].as_array().unwrap();
    let name_of = |id: &str| {
        packages
            .iter()
            .find(|p| p["id"] == id)
            .map(|p| p["name"].as_str().unwrap().to_owned())
    };
    assert!(
        packages.iter().all(|p| p["name"] != "sqlx-migrate"),
        "sqlx-migrate is in the dependency graph"
    );
    // `sqlx-macros-core` unconditionally turns on `migrate` in sqlx-core and the driver crates
    // (sqlx 0.8.6 Cargo.toml), so those internals always carry it. What decides whether the
    // `migrate!`/`Migrator` API is reachable are the crates that expose it, which must stay off.
    let mut checked = Vec::new();
    for node in meta["resolve"]["nodes"].as_array().unwrap() {
        let name = name_of(node["id"].as_str().unwrap()).unwrap();
        if !["sqlx", "sqlx-macros", "sqlx-macros-core"].contains(&name.as_str()) {
            continue;
        }
        let features: Vec<&str> = node["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_str().unwrap())
            .collect();
        assert!(
            !features.contains(&"migrate"),
            "{name} enables `migrate`: {features:?}"
        );
        checked.push(name);
    }
    checked.sort();
    assert_eq!(checked, ["sqlx", "sqlx-macros", "sqlx-macros-core"]);
}

fn session_count(admin: &str, name: &str) -> i64 {
    let out = std::process::Command::new("psql")
        .args([
            "-Atc",
            &format!("select count(*) from pg_stat_activity where datname = '{name}'"),
            admin,
        ])
        .output()
        .unwrap();
    String::from_utf8(out.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}

#[test]
fn drop_ends_own_live_sessions_without_force() {
    let db = TestDb::empty("xtask_drop_live_session").unwrap();
    let admin = TestEnv::get().unwrap().pg_admin_url.clone();
    let mut session = std::process::Command::new("psql")
        .args(["-Atc", "select pg_sleep(60)", &db.url()])
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut attached = false;
    for _ in 0..100 {
        if session_count(admin.as_str(), db.name()) > 0 {
            attached = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(attached, "psql never attached to {}", db.name());

    let target = DbTarget {
        admin_url: admin.clone(),
        name: db.name().to_owned(),
    };
    drop(&target).unwrap();
    let out = std::process::Command::new("psql")
        .args([
            "-Atc",
            &format!(
                "select count(*) from pg_database where datname = '{}'",
                db.name()
            ),
            admin.as_str(),
        ])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), "0");
    session.wait().unwrap();
}
