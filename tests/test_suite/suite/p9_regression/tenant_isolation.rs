//! Tenant isolation of the platform stores (design §8.23 common conventions, plan Task 55 group 1):
//! two organizations that use the same names, the same id shapes and the same keys neither see nor
//! affect each other's prompts, policies, skills, memory, vector stores, search tools, agents,
//! workflows and Redis state, and a refusal never tells a caller that the other organization's row
//! exists.
//!
//! The data-plane stores that the running server mounts are driven here through its HTTP routes
//! with two organizations, each with its own key: memory, skills and workflow runs, followed by a
//! scan of the whole Redis key space of the server. The stores whose routes need a feature
//! backend (prompts, policies, vector stores, search tools, agents, the semantic cache and the MCP
//! session index) are cited with the test that gives two organizations the same names there.
//!
//! Open: the smart-routing session affinity state waits for the `feature/smart-routing-runtime`
//! lane (plan Task 41b and 44c).

use litellm_infra_postgres::ids::to_uuid;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{Cited, assert_cited};
use crate::server::p3_wiring::{Live, Setup, send};
use crate::server::p9_wiring::{raw, with_second_org};

const SHARED_MEMORY_KEY: &str = "shared-memory-key";
const SHARED_SKILL_NAME: &str = "shared-skill-name";
const SHARED_WORKFLOW_TYPE: &str = "shared-workflow-type";

/// Lets the key of `ids` write workflow runs: design §8.23.14 grants a write only to a key with
/// `workflows:write` held by a platform admin, an organization admin or a service account, so the
/// fixture key (a team member with `inference`) is given the scope and its user the organization
/// admin role.
async fn may_write_workflows(pool: &sqlx::PgPool, ids: &litellm_test_suite::tenant::FixtureIds) {
    sqlx::query!(
        "UPDATE api_keys SET scopes = $2 WHERE id = $1",
        to_uuid(ids.key),
        &["inference".to_owned(), "workflows:write".to_owned()]
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, $5)",
        to_uuid(Ulid::new()),
        to_uuid(ids.user),
        to_uuid(ids.org),
        None::<uuid::Uuid>,
        "org_admin"
    )
    .execute(pool)
    .await
    .unwrap();
}

/// Every key of the server's Redis namespace, by `SCAN`.
async fn redis_keys(url: &str, prefix: &str) -> Vec<String> {
    let client = redis::Client::open(url).unwrap();
    let mut connection = client.get_multiplexed_async_connection().await.unwrap();
    let pattern = format!("{prefix}*");
    let mut keys = Vec::new();
    let mut cursor: u64 = 0;
    loop {
        let (next, page): (u64, Vec<String>) = redis::cmd("SCAN")
            .arg(cursor)
            .arg("MATCH")
            .arg(&pattern)
            .arg("COUNT")
            .arg(500)
            .query_async(&mut connection)
            .await
            .unwrap();
        keys.extend(page);
        if next == 0 {
            return keys;
        }
        cursor = next;
    }
}

fn json_body(reply: &crate::server::p3_wiring::Reply) -> Value {
    serde_json::from_str(&reply.body).unwrap_or(Value::Null)
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn matrix_covers_every_p9_store_and_redis_keyspace() {
    let mut live = Live::open("p9_tenant_matrix", Setup::default()).await;
    let one = live.key().to_owned();
    let org_one = *live.ids();
    let (org_two, two) = with_second_org(&mut live, "p9_tenant_matrix_restart").await;
    may_write_workflows(live.pool(), &org_one).await;
    may_write_workflows(live.pool(), &org_two).await;
    let port = live.server().port();

    // memory: the same key in both organizations is two rows, neither a conflict nor a leak
    for (key, value) in [(&one, "value-of-one"), (&two, "value-of-two")] {
        let created = send(
            port,
            &raw(
                "POST",
                "/v1/memory",
                Some(key),
                &json!({"key": SHARED_MEMORY_KEY, "value": value}).to_string(),
            ),
        )
        .await;
        assert!(
            created.status == 200 || created.status == 201,
            "{}",
            created.body
        );
    }
    let path = format!("/v1/memory/{SHARED_MEMORY_KEY}");
    let own_one = send(port, &raw("GET", &path, Some(&one), "")).await;
    let own_two = send(port, &raw("GET", &path, Some(&two), "")).await;
    assert!(own_one.body.contains("value-of-one") && !own_one.body.contains("value-of-two"));
    assert!(own_two.body.contains("value-of-two") && !own_two.body.contains("value-of-one"));
    let only_one = send(
        port,
        &raw(
            "POST",
            "/v1/memory",
            Some(&one),
            &json!({"key": "only-in-one", "value": "x"}).to_string(),
        ),
    )
    .await;
    assert!(
        only_one.status == 200 || only_one.status == 201,
        "{}",
        only_one.body
    );
    let foreign = send(port, &raw("GET", "/v1/memory/only-in-one", Some(&two), "")).await;
    assert_eq!(foreign.status, 404, "{}", foreign.body);
    let absent = send(
        port,
        &raw("GET", "/v1/memory/absent-everywhere", Some(&two), ""),
    )
    .await;
    assert_eq!(
        (foreign.status, !foreign.body.is_empty()),
        (absent.status, !absent.body.is_empty()),
        "a row of another organization answers like one that does not exist"
    );

    // skills: the same name in both organizations, each id readable only by its own organization
    let mut skills = Vec::new();
    for ids in [&org_one, &org_two] {
        let id = Ulid::new();
        let owner = format!("user:{}", ids.user);
        sqlx::query!(
            "INSERT INTO skills (id, owner_org, name, team_id, owner_principal)
             VALUES ($1, $2, $3, $4, $5)",
            to_uuid(id),
            to_uuid(ids.org),
            SHARED_SKILL_NAME,
            to_uuid(ids.team),
            owner
        )
        .execute(live.pool())
        .await
        .unwrap();
        skills.push(id);
    }
    let local = "?custom_llm_provider=litellm_proxy";
    for (key, mine, theirs) in [(&one, skills[0], skills[1]), (&two, skills[1], skills[0])] {
        let listed = send(
            port,
            &raw("GET", &format!("/v1/skills{local}"), Some(key), ""),
        )
        .await;
        assert_eq!(listed.status, 200, "{}", listed.body);
        assert!(listed.body.contains(&mine.to_string()), "{}", listed.body);
        assert!(
            !listed.body.contains(&theirs.to_string()),
            "{}",
            listed.body
        );
        let read = send(
            port,
            &raw(
                "GET",
                &format!("/v1/skills/litellm_skill_{theirs}{local}"),
                Some(key),
                "",
            ),
        )
        .await;
        assert_eq!(read.status, 404, "{}", read.body);
    }

    // workflow runs: the same type in both organizations, a run id answers only its owner
    let mut runs = Vec::new();
    for key in [&one, &two] {
        let created = send(
            port,
            &raw(
                "POST",
                "/v1/workflows/runs",
                Some(key),
                &json!({"workflow_type": SHARED_WORKFLOW_TYPE, "input": {}}).to_string(),
            ),
        )
        .await;
        assert_eq!(created.status, 200, "{}", created.body);
        let id = json_body(&created)["run_id"].as_str().unwrap().to_owned();
        runs.push(id);
    }
    assert_ne!(runs[0], runs[1]);
    for (key, mine, theirs) in [(&one, &runs[0], &runs[1]), (&two, &runs[1], &runs[0])] {
        let own = send(
            port,
            &raw("GET", &format!("/v1/workflows/runs/{mine}"), Some(key), ""),
        )
        .await;
        assert_eq!(own.status, 200, "{}", own.body);
        let other = send(
            port,
            &raw(
                "GET",
                &format!("/v1/workflows/runs/{theirs}"),
                Some(key),
                "",
            ),
        )
        .await;
        assert_eq!(other.status, 404, "{}", other.body);
        let listed = send(port, &raw("GET", "/v1/workflows/runs", Some(key), "")).await;
        assert_eq!(listed.status, 200, "{}", listed.body);
        assert!(!listed.body.contains(theirs.as_str()), "{}", listed.body);
    }

    // Redis: no key carries a name that two organizations share, and none carries both
    // organizations' ids, so no key can be shared between them
    let config = live.config_with(|_| {});
    let url = config["redis"]["url"].as_str().unwrap().to_owned();
    let prefix = config["redis"]["key_prefix"].as_str().unwrap().to_owned();
    for key in redis_keys(&url, &prefix).await {
        for shared in [SHARED_MEMORY_KEY, SHARED_SKILL_NAME, SHARED_WORKFLOW_TYPE] {
            assert!(
                !key.contains(shared),
                "a shared name is in the Redis key {key}"
            );
        }
        let (a, b) = (org_one.org.to_string(), org_two.org.to_string());
        assert!(
            !(key.contains(&a) && key.contains(&b)),
            "the Redis key {key} carries both organizations"
        );
    }
}

#[test]
fn the_stores_behind_a_feature_backend_are_pinned_by_that_features_test() {
    assert_cited(&[
        Cited {
            family: "prompts",
            file: "app/prompts/service.rs",
            test: "another_organization_cannot_tell_a_private_prompt_exists",
        },
        Cited {
            family: "policies and attachments",
            file: "app/policy/admin.rs",
            test: "another_orgs_policy_and_attachment_do_not_exist_for_an_org_admin",
        },
        Cited {
            family: "policy resolution",
            file: "app/policy/resolver.rs",
            test: "org_private_attachment_never_matches_another_org",
        },
        Cited {
            family: "skills",
            file: "app/platform/skills.rs",
            test: "foreign_team_skill_read_and_delete_are_404",
        },
        Cited {
            family: "memory",
            file: "app/platform/memory.rs",
            test: "same_key_in_two_orgs_neither_conflicts_nor_leaks_existence_via_409",
        },
        Cited {
            family: "vector store in a query",
            file: "app/resources/vector_stores/rag_retrieval.rs",
            test: "vector_store_of_another_team_is_404",
        },
        Cited {
            family: "vector store in an ingest",
            file: "app/resources/vector_stores/rag_ingest.rs",
            test: "foreign_vector_store_id_anywhere_in_the_request_is_404_before_any_byte_is_read",
        },
        Cited {
            family: "search tools",
            file: "app/inference/search.rs",
            test: "a_tool_of_another_org_or_an_ungranted_global_tool_is_not_found",
        },
        Cited {
            family: "agents",
            file: "app/agents/service.rs",
            test: "foreign_org_agent_is_404",
        },
        Cited {
            family: "workflows",
            file: "app/platform/workflows.rs",
            test: "foreign_run_is_404",
        },
        Cited {
            family: "plugins",
            file: "app/platform/plugin_admin.rs",
            test: "an_organizations_plugin_does_not_exist_for_another_organization",
        },
        Cited {
            family: "marketplace",
            file: "app/platform/marketplace.rs",
            test: "a_keyed_reader_sees_its_organizations_plugins_and_never_another_organizations",
        },
        Cited {
            family: "semantic cache namespace",
            file: "app/cache/semantic.rs",
            test: "semantic_namespace_isolates_teams_groups_and_config_versions",
        },
        Cited {
            family: "MCP session index in Redis",
            file: "infra_redis/mcp.rs",
            test: "org_listing_never_shows_a_session_of_another_org",
        },
    ]);
}
