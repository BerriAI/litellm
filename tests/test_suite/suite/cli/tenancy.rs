//! `litellm orgs`, `teams` and `users` against a real management API: create, list, get, update
//! with the version that was read, and delete.

use std::process::Output;

use serde_json::{Value, json};
use serial_test::serial;

use super::login_e2e::Gateway;
use super::{Home, run_cli, stderr, stdout};
use crate::server::p6_wiring::MASTER;

const MASTER_KEY: &[(&str, &str)] = &[("LITELLM_API_KEY", MASTER)];

struct Cli<'a> {
    home: &'a Home,
    base: &'a str,
}

impl Cli<'_> {
    async fn run(&self, stdin: Option<&Value>, args: &[&str]) -> Output {
        let stdin = stdin.map(Value::to_string);
        run_cli(self.home, self.base, MASTER_KEY, stdin.as_deref(), args).await
    }

    /// Runs a command that must succeed and returns what it printed.
    async fn json(&self, stdin: Option<&Value>, args: &[&str]) -> Value {
        let output = self.run(stdin, args).await;
        assert!(output.status.success(), "{args:?}: {}", stderr(&output));
        serde_json::from_str(&stdout(&output)).unwrap()
    }

    async fn ids(&self, resource: &str) -> Vec<String> {
        self.json(None, &[resource, "list"])
            .await
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|row| row["id"].as_str().map(str::to_owned))
            .collect()
    }
}

fn id(created: &Value) -> String {
    created["id"].as_str().unwrap().to_owned()
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn org_team_user_crud_roundtrip() {
    let gateway = Gateway::with_master_key("cli_tenancy_crud").await;
    gateway.bootstrap().await;
    let home = Home::new("cli_tenancy_crud_home");
    let cli = Cli {
        home: &home,
        base: gateway.base.as_str(),
    };

    let org = cli
        .json(Some(&json!({"name": "cli-org"})), &["orgs", "create", "-"])
        .await;
    let org_id = id(&org);
    assert!(cli.ids("orgs").await.contains(&org_id));
    assert_eq!(
        cli.json(None, &["orgs", "get", &org_id]).await["name"],
        "cli-org"
    );
    cli.json(
        Some(&json!({"name": "cli-org-renamed"})),
        &["orgs", "update", &org_id, "-"],
    )
    .await;
    assert_eq!(
        cli.json(None, &["orgs", "get", &org_id]).await["name"],
        "cli-org-renamed"
    );

    let team = cli
        .json(
            Some(&json!({"org_id": org_id, "name": "cli-team"})),
            &["teams", "create", "-"],
        )
        .await;
    let team_id = id(&team);
    assert!(cli.ids("teams").await.contains(&team_id));
    assert_eq!(
        cli.json(None, &["teams", "get", &team_id]).await["name"],
        "cli-team"
    );
    cli.json(
        Some(&json!({"name": "cli-team-renamed"})),
        &["teams", "update", &team_id, "-"],
    )
    .await;
    assert_eq!(
        cli.json(None, &["teams", "get", &team_id]).await["name"],
        "cli-team-renamed"
    );

    let user = cli
        .json(
            Some(&json!({"email": "cli-user@example.test"})),
            &["users", "create", "-"],
        )
        .await;
    let user_id = id(&user);
    assert!(cli.ids("users").await.contains(&user_id));
    assert_eq!(
        cli.json(None, &["users", "get", &user_id]).await["email"],
        "cli-user@example.test"
    );
    cli.json(
        Some(&json!({"display_name": "CLI User"})),
        &["users", "update", &user_id, "-"],
    )
    .await;
    assert_eq!(
        cli.json(None, &["users", "get", &user_id]).await["display_name"],
        "CLI User"
    );

    for (resource, id) in [("users", &user_id), ("teams", &team_id), ("orgs", &org_id)] {
        let deleted = cli.run(None, &[resource, "delete", id]).await;
        assert!(deleted.status.success(), "{resource}: {}", stderr(&deleted));
        assert!(!cli.ids(resource).await.contains(id), "{resource} {id}");
        let gone = cli.run(None, &[resource, "get", id]).await;
        assert_eq!(gone.status.code(), Some(5), "{resource}: {}", stderr(&gone));
    }
}
