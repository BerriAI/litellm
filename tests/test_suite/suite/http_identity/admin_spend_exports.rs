//! `/admin/v1/spend/exports` and the two export jobs (plan P10 Task 25; design §8.11 exports,
//! §8.16) over real PostgreSQL: the artifact is the rollup rows of the range, cut into gzip
//! chunks, scoped to the requester and cleaned up after seven days.

use std::io::Read;

use bytes::Bytes;
use flate2::read::MultiGzDecoder;
use http::{Method, StatusCode};
use litellm_app::admin::exports::{SpendExportCleanup, SpendExportJob};
use litellm_app::jobs::Job;
use litellm_domain::authz::Role;
use litellm_infra_integrations_finops::spend_export::SpendExportEncoders;
use litellm_infra_postgres::spend_exports::PgSpendExports;
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::spend_exports::{ExportError, SpendExportJobRepo};
use serde_json::{Value, json};
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::admin_spend::{DAY, foreign_team, member};
use super::{body_bytes, body_json};

const EXPORT_JOB: JobName = JobName("spend_export");

async fn elect(pool: &PgPool, epoch: i64) -> LeaderLease {
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
         ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
        EXPORT_JOB.0,
        epoch
    )
    .execute(pool)
    .await
    .unwrap();
    LeaderLease {
        job: EXPORT_JOB,
        epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
        instance: litellm_domain::ids::InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

async fn run_job(rig: &AdminRig, max_rows: u64) {
    let lease = elect(&rig.base.pool, 1).await;
    SpendExportJob {
        repo: PgSpendExports::new(&rig.base.pools),
        encoders: SpendExportEncoders,
        max_rows,
    }
    .run_once(&lease)
    .await
    .unwrap();
}

/// One org_team rollup row of `org`/`team` for `day`, one resource.
async fn seed_row(pool: &PgPool, org: &str, team: &str, day: &str, resource: u128, cost: &str) {
    sqlx::query!(
        "INSERT INTO spend_rollups
           (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider,
            cost, metered_only_cost, input_tokens, output_tokens, requests)
         VALUES ('org_team', $1, 'day', $2::text::date, 'model_group', $3, 'openai',
                 $4::text::numeric, 0.5, 11, 22, 3)",
        format!("{org}:{team}"),
        day,
        Uuid::from_u128(resource),
        cost
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn seed_three(rig: &AdminRig) {
    let (org, team) = (rig.base.org.to_string(), rig.base.team.to_string());
    seed_row(&rig.base.pool, &org, &team, "2026-03-10", 1, "1.25").await;
    seed_row(&rig.base.pool, &org, &team, "2026-03-11", 2, "2.50").await;
    seed_row(&rig.base.pool, &org, &team, "2026-03-12", 3, "0.10").await;
    // Outside the range, and another organization's row: neither is exported.
    seed_row(&rig.base.pool, &org, &team, "2026-04-02", 4, "9.99").await;
    seed_row(
        &rig.base.pool,
        &Ulid::new().to_string(),
        &team,
        DAY,
        5,
        "8.88",
    )
    .await;
}

fn export_body(rig: &AdminRig, format: &str) -> Value {
    json!({"org_id": rig.base.org.to_string(), "format": format, "from": "2026-03-01", "to": "2026-04-01"})
}

async fn create(
    rig: &AdminRig,
    who: &Browser,
    idem: Option<&str>,
    body: &Value,
) -> (StatusCode, Value) {
    let mut req = who
        .write(Method::POST, "/admin/v1/spend/exports")
        .json(body);
    if let Some(idem) = idem {
        req = req.header("idempotency-key", idem);
    }
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn state(rig: &AdminRig, who: &Browser, id: &str) -> (StatusCode, Value) {
    let resp = who
        .get(&format!("/admin/v1/spend/exports/{id}"))
        .send(&rig.app)
        .await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn download(rig: &AdminRig, who: &Browser, id: &str) -> (StatusCode, Vec<u8>) {
    let resp = who
        .get(&format!("/admin/v1/spend/exports/{id}/download"))
        .send(&rig.app)
        .await;
    let status = resp.status();
    (status, body_bytes(resp).await)
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    MultiGzDecoder::new(bytes).read_to_end(&mut out).unwrap();
    out
}

#[tokio::test]
async fn csv_round_trip_equals_the_rollup_rows_for_the_range() {
    let rig = AdminRig::new("export_csv").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    seed_three(&rig).await;
    let (status, made) = create(&rig, &admin, Some("e1"), &export_body(&rig, "csv")).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(made["state"], "queued");
    let id = made["id"].as_str().unwrap().to_owned();
    run_job(&rig, 1_000).await;
    let (_, done) = state(&rig, &admin, &id).await;
    assert_eq!(done["state"], "succeeded");
    assert_eq!(done["row_count"], 3);
    let (status, bytes) = download(&rig, &admin, &id).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(gunzip(&bytes)).unwrap();
    let mut lines = text.split("\r\n").filter(|l| !l.is_empty());
    assert_eq!(
        lines.next().unwrap(),
        "org_id,team_id,day,resource_kind,resource_id,provider,cost,metered_only_cost,input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,requests"
    );
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
    assert_eq!(rows.len(), 3);
    let costs: Vec<&str> = rows.iter().map(|r| r[6]).collect();
    assert_eq!(costs, vec!["1.25", "2.50", "0.10"]);
    assert_eq!(rows[0][0], rig.base.org.to_string());
    assert_eq!(rows[0][1], rig.base.team.to_string());
    assert_eq!(rows[0][2], "2026-03-10");
    assert_eq!(rows[0][8], "11");
    assert_eq!(rows[0][12], "3");
    assert_eq!(done["byte_count"], i64::try_from(bytes.len()).unwrap());
}

#[tokio::test]
async fn parquet_round_trip_equals_the_rollup_rows() {
    use arrow_array::{Array, Decimal128Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let rig = AdminRig::new("export_parquet").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    seed_three(&rig).await;
    let (_, made) = create(&rig, &admin, Some("p1"), &export_body(&rig, "parquet")).await;
    let id = made["id"].as_str().unwrap().to_owned();
    run_job(&rig, 1_000).await;
    let (status, bytes) = download(&rig, &admin, &id).await;
    assert_eq!(status, StatusCode::OK);
    let file = Bytes::from(gunzip(&bytes));
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut days = Vec::new();
    let mut costs = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let day = batch.column_by_name("day").unwrap();
        let day = day.as_any().downcast_ref::<StringArray>().unwrap();
        let cost = batch.column_by_name("cost").unwrap();
        let cost = cost.as_any().downcast_ref::<Decimal128Array>().unwrap();
        for i in 0..batch.num_rows() {
            days.push(day.value(i).to_owned());
            costs.push(cost.value(i));
        }
    }
    assert_eq!(days, vec!["2026-03-10", "2026-03-11", "2026-03-12"]);
    let scale = 10_i128.pow(18);
    assert_eq!(
        costs,
        vec![125 * scale / 100, 250 * scale / 100, 10 * scale / 100]
    );
}

#[tokio::test]
async fn download_streams_chunks_in_order_across_instances() {
    let rig = AdminRig::new("export_order").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let (_, made) = create(&rig, &admin, Some("o1"), &export_body(&rig, "csv")).await;
    let id: Ulid = made["id"].as_str().unwrap().parse().unwrap();
    // The chunks sit in the database, not in any instance: they are stored out of order and the
    // download must still read them by `seq`.
    let gz = |text: &str| {
        use std::io::Write;
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(text.as_bytes()).unwrap();
        enc.finish().unwrap()
    };
    for (seq, text) in [(2_i32, "third\n"), (0, "first\n"), (1, "second\n")] {
        sqlx::query!(
            "INSERT INTO spend_export_chunks (export_id, seq, content) VALUES ($1, $2, $3)",
            Uuid::from(id),
            seq,
            gz(text)
        )
        .execute(&rig.base.pool)
        .await
        .unwrap();
    }
    sqlx::query!(
        "UPDATE spend_exports SET state = 'succeeded' WHERE id = $1",
        Uuid::from(id)
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let (status, bytes) = download(&rig, &admin, &id.to_string()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        String::from_utf8(gunzip(&bytes)).unwrap(),
        "first\nsecond\nthird\n"
    );
}

#[tokio::test]
async fn chunk_never_exceeds_8_mib_and_is_compressed() {
    let rig = AdminRig::new("export_chunks").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let (org, team) = (rig.base.org.to_string(), rig.base.team.to_string());
    sqlx::query!(
        "INSERT INTO spend_rollups
           (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider,
            cost, requests)
         SELECT 'org_team', $1, 'day', DATE '2026-03-10', 'model_group', gen_random_uuid(),
                'provider-' || (n % 7), (n % 1000)::numeric / 100, n
           FROM generate_series(1, 90000) AS n",
        format!("{org}:{team}")
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let (_, made) = create(&rig, &admin, Some("c1"), &export_body(&rig, "csv")).await;
    let id = made["id"].as_str().unwrap().to_owned();
    run_job(&rig, 1_000_000).await;
    let (_, done) = state(&rig, &admin, &id).await;
    assert_eq!(done["state"], "succeeded");
    assert_eq!(done["row_count"], 90_000);
    let chunks = sqlx::query!(
        r#"SELECT seq, octet_length(content) AS "size!", substring(content from 1 for 2) AS "magic!"
             FROM spend_export_chunks ORDER BY seq"#
    )
    .fetch_all(&rig.base.pool)
    .await
    .unwrap();
    assert!(chunks.len() >= 2, "{} chunks", chunks.len());
    let total: i64 = chunks.iter().map(|c| i64::from(c.size)).sum();
    for chunk in &chunks {
        assert!(chunk.size <= 8 * 1024 * 1024);
        assert_eq!(
            chunk.magic,
            vec![0x1f, 0x8b],
            "every chunk is a gzip member"
        );
    }
    assert_eq!(done["byte_count"], total);
    let (_, bytes) = download(&rig, &admin, &id).await;
    let raw = gunzip(&bytes);
    assert!(bytes.len() < raw.len(), "the artifact is compressed");
    assert_eq!(
        raw.split(|b| *b == b'\n').filter(|l| !l.is_empty()).count(),
        90_001
    );
}

#[tokio::test]
async fn row_cap_stops_the_job_with_a_failure_state() {
    let rig = AdminRig::new("export_cap").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    seed_three(&rig).await;
    let (_, made) = create(&rig, &admin, Some("r1"), &export_body(&rig, "csv")).await;
    let id = made["id"].as_str().unwrap().to_owned();
    run_job(&rig, 2).await;
    let (_, failed) = state(&rig, &admin, &id).await;
    assert_eq!(failed["state"], "failed");
    assert_eq!(failed["error_code"], "row_cap_exceeded");
    let chunks = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_export_chunks"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(chunks, 0, "a failed export keeps no partial artifact");
    assert_eq!(download(&rig, &admin, &id).await.0, StatusCode::CONFLICT);
}

#[tokio::test]
async fn more_than_two_running_per_org_is_429() {
    let rig = AdminRig::new("export_limit").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let body = export_body(&rig, "csv");
    assert_eq!(
        create(&rig, &admin, Some("a"), &body).await.0,
        StatusCode::CREATED
    );
    assert_eq!(
        create(&rig, &admin, Some("b"), &body).await.0,
        StatusCode::CREATED
    );
    let resp = admin
        .write(Method::POST, "/admin/v1/spend/exports")
        .json(&body)
        .header("idempotency-key", "c")
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(resp.headers().contains_key("retry-after"));
    // The refused request left nothing behind: its key is free once a slot opens.
    run_job(&rig, 1_000).await;
    assert_eq!(
        create(&rig, &admin, Some("c"), &body).await.0,
        StatusCode::CREATED
    );
    let total = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_exports"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(total, 3);
}

#[tokio::test]
async fn download_by_another_user_or_org_is_404() {
    let rig = AdminRig::new("export_visibility").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    seed_three(&rig).await;
    let (org_member, _, _) =
        member(&rig, "m@example.test", Role::Member, Some(rig.base.team)).await;
    let (foreign_org, _) = foreign_team(&rig).await;
    let outsider = rig.browser_with("out@example.test", None, false).await;
    let outsider_id = sqlx::query_scalar!("SELECT id FROM users WHERE email = 'out@example.test'")
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    rig.base
        .tenancy
        .add_membership(
            &rig.base.root,
            litellm_ports::tenancy::NewMembership {
                user: litellm_domain::ids::UserId::new(Ulid::from(outsider_id)),
                org: foreign_org,
                team: None,
                project: None,
                role: Role::OrgAdmin,
            },
        )
        .await
        .unwrap();
    let (_, made) = create(&rig, &admin, Some("v1"), &export_body(&rig, "csv")).await;
    let id = made["id"].as_str().unwrap().to_owned();
    run_job(&rig, 1_000).await;
    assert_eq!(download(&rig, &admin, &id).await.0, StatusCode::OK);
    for who in [&org_member, &outsider] {
        assert_eq!(state(&rig, who, &id).await.0, StatusCode::NOT_FOUND);
        assert_eq!(download(&rig, who, &id).await.0, StatusCode::NOT_FOUND);
    }
    let own_org_admin = rig.browser_with("oa@example.test", None, true).await;
    assert_eq!(download(&rig, &own_org_admin, &id).await.0, StatusCode::OK);
}

#[tokio::test]
async fn org_admin_exports_only_own_org() {
    let rig = AdminRig::new("export_org_admin").await;
    rig.bootstrap().await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let (foreign_org, _) = foreign_team(&rig).await;
    let (status, _) = create(&rig, &org_admin, Some("own"), &export_body(&rig, "csv")).await;
    assert_eq!(status, StatusCode::CREATED);
    let mut other = export_body(&rig, "csv");
    other["org_id"] = json!(foreign_org.to_string());
    assert_eq!(
        create(&rig, &org_admin, Some("foreign"), &other).await.0,
        StatusCode::NOT_FOUND
    );
    // A team admin reads a team, not the organization: it may not export it.
    let (team_admin, _, _) = member(
        &rig,
        "ta@example.test",
        Role::TeamAdmin,
        Some(rig.base.team),
    )
    .await;
    assert_eq!(
        create(&rig, &team_admin, Some("ta"), &export_body(&rig, "csv"))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    let nobody = rig.browser_with("nobody@example.test", None, false).await;
    let (status, refused) = create(&rig, &nobody, Some("nb"), &export_body(&rig, "csv")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&refused), "forbidden");
}

#[tokio::test]
async fn cleanup_deletes_chunks_after_7_days_and_marks_expired() {
    let rig = AdminRig::new("export_cleanup").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    seed_three(&rig).await;
    let (_, old) = create(&rig, &admin, Some("old"), &export_body(&rig, "csv")).await;
    let (_, fresh) = create(&rig, &admin, Some("fresh"), &export_body(&rig, "csv")).await;
    run_job(&rig, 1_000).await;
    let window = sqlx::query_scalar!(
        r#"SELECT extract(epoch FROM expires_at - created_at)::float8 AS "secs!"
             FROM spend_exports LIMIT 1"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert!(
        (window - 7.0 * 86_400.0).abs() < 1.0,
        "expires seven days after the request"
    );
    let old_id = old["id"].as_str().unwrap();
    sqlx::query!(
        "UPDATE spend_exports SET expires_at = now() - interval '1 minute' WHERE id = $1",
        Uuid::from(old_id.parse::<Ulid>().unwrap())
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let lease = elect(&rig.base.pool, 1).await;
    SpendExportCleanup {
        repo: PgSpendExports::new(&rig.base.pools),
    }
    .run_once(&lease)
    .await
    .unwrap();
    assert_eq!(state(&rig, &admin, old_id).await.1["state"], "expired");
    assert_eq!(download(&rig, &admin, old_id).await.0, StatusCode::CONFLICT);
    let fresh_id = fresh["id"].as_str().unwrap();
    assert_eq!(state(&rig, &admin, fresh_id).await.1["state"], "succeeded");
    assert_eq!(download(&rig, &admin, fresh_id).await.0, StatusCode::OK);
    let left = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM spend_export_chunks WHERE export_id = $1"#,
        Uuid::from(old_id.parse::<Ulid>().unwrap())
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(left, 0);
}

#[tokio::test]
async fn stale_leader_writes_nothing() {
    let rig = AdminRig::new("export_fence").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    seed_three(&rig).await;
    let (_, made) = create(&rig, &admin, Some("f1"), &export_body(&rig, "csv")).await;
    let id: Ulid = made["id"].as_str().unwrap().parse().unwrap();
    let repo = PgSpendExports::new(&rig.base.pools);
    let old = elect(&rig.base.pool, 1).await;
    let claimed = repo
        .claim_next(&old)
        .await
        .unwrap()
        .expect("the queued export");
    // A newer leader is elected: the old one may neither store a chunk nor end the export.
    let _new = elect(&rig.base.pool, 2).await;
    let stale = repo.append_chunk(&old, id, 0, b"late").await;
    assert!(
        matches!(stale, Err(ExportError::Fenced(JobError::Fenced { .. }))),
        "{stale:?}"
    );
    let ended = repo
        .finish(
            &old,
            id,
            &litellm_ports::spend_exports::ExportEnd::Succeeded { rows: 1, bytes: 1 },
        )
        .await;
    assert!(matches!(ended, Err(ExportError::Fenced(_))));
    let job = SpendExportJob {
        repo: PgSpendExports::new(&rig.base.pools),
        encoders: SpendExportEncoders,
        max_rows: 1_000,
    };
    assert!(matches!(
        job.run_once(&old).await,
        Err(JobError::Fenced { .. })
    ));
    let chunks = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_export_chunks"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(chunks, 0);
    assert_eq!(
        state(&rig, &admin, &claimed.id.to_string()).await.1["state"],
        "running"
    );
    // The new leader takes the abandoned export over and finishes it.
    let current = elect(&rig.base.pool, 2).await;
    job.run_once(&current).await.unwrap();
    assert_eq!(
        state(&rig, &admin, &id.to_string()).await.1["state"],
        "succeeded"
    );
}

#[tokio::test]
async fn requires_idempotency_key_and_replay_returns_the_same_export() {
    let rig = AdminRig::new("export_idempotent").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let body = export_body(&rig, "csv");
    let (status, missing) = create(&rig, &admin, None, &body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code(&missing), "idempotency_key_required");
    let (status, first) = create(&rig, &admin, Some("same"), &body).await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, again) = create(&rig, &admin, Some("same"), &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again["id"], first["id"]);
    let mut other = body.clone();
    other["format"] = json!("parquet");
    let (status, mismatch) = create(&rig, &admin, Some("same"), &other).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&mismatch), "idempotency_mismatch");
    let total = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_exports"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(total, 1);
}

#[tokio::test]
async fn requester_who_lost_the_org_role_gets_404_on_its_own_export() {
    let rig = AdminRig::new("export_stale_role").await;
    rig.bootstrap().await;
    seed_three(&rig).await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let (_, made) = create(&rig, &org_admin, Some("s1"), &export_body(&rig, "csv")).await;
    let id = made["id"].as_str().unwrap().to_owned();
    run_job(&rig, 1_000).await;
    assert_eq!(download(&rig, &org_admin, &id).await.0, StatusCode::OK);
    sqlx::query!(
        "DELETE FROM memberships
          WHERE user_id = (SELECT id FROM users WHERE email = 'oa@example.test')"
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    // The session is still valid; its authority is gone, and so is its access to the artifact.
    assert_eq!(state(&rig, &org_admin, &id).await.0, StatusCode::NOT_FOUND);
    assert_eq!(
        download(&rig, &org_admin, &id).await.0,
        StatusCode::NOT_FOUND
    );
}
