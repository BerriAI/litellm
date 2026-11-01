use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use litellm_infra_postgres::ids::to_uuid;
use serial_test::serial;

use super::{Fixture, STARTUP, instance_id};

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn data_plane_does_not_run_admin_jobs() {
    let fx = Fixture::new("server_roles");
    let data_plane = fx.spawn(
        "server_roles_data_plane",
        &fx.config(),
        &["--role", "data-plane"],
    );
    let admin = fx.spawn("server_roles_admin", &fx.config(), &["--role", "admin"]);
    data_plane.wait_ready(STARTUP).await.unwrap();
    admin.wait_ready(STARTUP).await.unwrap();
    let data_plane_id = to_uuid(instance_id(&data_plane).await.ulid());
    let admin_id = to_uuid(instance_id(&admin).await.ulid());

    let pool = fx.db.pool().await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let leaders = sqlx::query!(
            "SELECT job_name, leader_instance_id FROM job_runs \
             WHERE job_name IN ('heartbeat_cleanup', 'kek_rewrap') ORDER BY job_name"
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        for row in &leaders {
            assert_eq!(
                row.leader_instance_id,
                Some(admin_id),
                "{} led by a non-admin instance",
                row.job_name
            );
        }
        if leaders.len() == 2 {
            break;
        }
        assert!(Instant::now() < deadline, "admin jobs not elected");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let beating: BTreeSet<_> = sqlx::query_scalar!("SELECT instance_id FROM instance_heartbeats")
        .fetch_all(&pool)
        .await
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(beating, BTreeSet::from([data_plane_id, admin_id]));
    pool.close().await;
}
