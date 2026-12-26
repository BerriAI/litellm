//! The statements behind services, the APIs agent sessions reach through the proxy.

use litellm_db::Error;
use serde_json::value::RawValue;
use sqlx::{PgExecutor, types::Json};

use crate::RawJson;

/// One stored service. `auth` names where its key goes and which secret holds it, never the key.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct Service {
    pub service_id: String,
    pub name: String,
    pub r#type: String,
    pub settings: RawJson,
    pub source: String,
    pub auth: RawJson,
    pub how_to_use: String,
    pub enabled: bool,
}

/// The services one person's teams are given, with the stored ones among them. `usable` says whether an agent may
/// act for this person at all.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(serde::Serialize)]
pub struct PersonServices {
    pub usable: bool,
    pub person_services: Vec<String>,
    pub team_services: Vec<String>,
    pub stored_services: RawJson,
}

/// What an admin says about a service, stored whole on every write.
pub struct ServiceDefinition<'a> {
    pub name: &'a str,
    pub r#type: &'a str,
    /// What only this type of service has.
    pub settings: &'a RawValue,
    pub source: &'a str,
    pub auth: &'a RawValue,
    pub how_to_use: &'a str,
    pub enabled: bool,
}

pub(super) async fn insert_service(
    executor: impl PgExecutor<'_>,
    service_id: &str,
    service: &ServiceDefinition<'_>,
    created_by: Option<&str>,
) -> Result<bool, Error> {
    let done = sqlx::query_file!(
        "src/service/queries/insert_service.sql",
        service_id,
        service.name,
        service.r#type,
        Json(service.settings) as _,
        service.source,
        Json(service.auth) as _,
        service.how_to_use,
        service.enabled,
        created_by,
    )
    .execute(executor)
    .await?;
    Ok(done.rows_affected() == 1)
}

pub(super) async fn update_service(
    executor: impl PgExecutor<'_>,
    service: &ServiceDefinition<'_>,
    updated_by: Option<&str>,
) -> Result<bool, Error> {
    let done = sqlx::query_file!(
        "src/service/queries/update_service.sql",
        service.name,
        service.r#type,
        Json(service.settings) as _,
        service.source,
        Json(service.auth) as _,
        service.how_to_use,
        service.enabled,
        updated_by,
    )
    .execute(executor)
    .await?;
    Ok(done.rows_affected() == 1)
}

pub(super) async fn delete_service(
    executor: impl PgExecutor<'_>,
    name: &str,
) -> Result<bool, Error> {
    let done = sqlx::query_file!("src/service/queries/delete_service.sql", name)
        .execute(executor)
        .await?;
    Ok(done.rows_affected() == 1)
}

pub(super) async fn find_services(
    executor: impl PgExecutor<'_>,
    names: Option<&[String]>,
) -> Result<Vec<Service>, Error> {
    Ok(
        sqlx::query_file_as!(Service, "src/service/queries/find_services.sql", names as _)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn find_person_services(
    executor: impl PgExecutor<'_>,
    user_id: &str,
) -> Result<PersonServices, Error> {
    Ok(sqlx::query_file_as!(
        PersonServices,
        "src/service/queries/find_person_services.sql",
        user_id,
    )
    .fetch_one(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use rstest::rstest;
    use serde_json::value::RawValue;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{
        ServiceDefinition, delete_service, find_person_services, find_services, insert_service,
        update_service,
    };
    use crate::{
        SessionParties, agent_session::find_session_standing, test_support::database_pool,
    };

    fn raw(json: &str) -> Result<Box<RawValue>, serde_json::Error> {
        RawValue::from_string(json.to_owned())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_name_is_taken_once_and_a_change_keeps_the_service_id(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let (settings, moved_settings) = (raw(r#"{"url":"a"}"#)?, raw(r#"{"url":"b"}"#)?);
        let auth = raw("[]")?;
        let first = ServiceDefinition {
            name: "svc-test-a",
            r#type: "http",
            settings: &settings,
            source: "default",
            auth: &auth,
            how_to_use: "read only",
            enabled: true,
        };
        let moved = ServiceDefinition {
            settings: &moved_settings,
            enabled: false,
            ..first
        };
        let unknown = ServiceDefinition {
            name: "svc-test-none",
            ..moved
        };

        assert!(insert_service(&mut *tx, "id-1", &first, Some("admin")).await?);
        assert!(!insert_service(&mut *tx, "id-2", &moved, None).await?);
        let names = ["svc-test-a".to_owned(), "svc-test-none".to_owned()];
        let stored = find_services(&mut *tx, Some(&names)).await?;
        assert!(update_service(&mut *tx, &moved, None).await?);
        assert!(!update_service(&mut *tx, &unknown, None).await?);
        let changed = find_services(&mut *tx, Some(&names)).await?;

        let seen = |services: &[super::Service]| {
            services
                .iter()
                .map(|service| {
                    (
                        service.service_id.clone(),
                        service.r#type.clone(),
                        service.settings.0.get().replace(' ', ""),
                        service.enabled,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            seen(&stored),
            [("id-1".into(), "http".into(), settings.get().into(), true)]
        );
        assert_eq!(
            seen(&changed),
            [(
                "id-1".into(),
                "http".into(),
                moved_settings.get().into(),
                false
            )]
        );
        assert!(delete_service(&mut *tx, "svc-test-a").await?);
        assert!(!delete_service(&mut *tx, "svc-test-a").await?);
        assert!(find_services(&mut *tx, Some(&names)).await?.is_empty());
        Ok(())
    }

    async fn insert_people_and_teams(
        tx: &mut Transaction<'_, Postgres>,
    ) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::raw_sql(
            r#"
            INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, services)
            VALUES ('svc-perm-team', ARRAY['svc-direct']), ('svc-perm-other', ARRAY['svc-hidden']);
            INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_service_names, updated_at)
            VALUES ('svc-group', 'svc-group', ARRAY['svc-group'], NOW());
            INSERT INTO "LiteLLM_TeamTable"
                (team_id, members, admins, models, blocked, members_with_roles, object_permission_id, access_group_ids)
            VALUES ('svc-team', '{}', '{}', '{}', false,
                    '[{"role": "user", "user_id": "svc-alice"}, {"role": "admin", "user_id": "svc-admin"}]',
                    'svc-perm-team', ARRAY['svc-group']),
                   ('svc-blocked', '{}', '{}', '{}', true, '[{"role": "user", "user_id": "svc-alice"}]',
                    'svc-perm-other', '{}'),
                   ('svc-other', '{}', '{}', '{}', false, '{}', 'svc-perm-other', '{}');
            INSERT INTO "LiteLLM_UserTable" (user_id, user_role, metadata, models, object_permission_id)
            VALUES ('svc-alice', 'internal_user', '{}', '{}', 'svc-perm-team'),
                   ('svc-bob', NULL, '{}', '{}', NULL),
                   ('svc-admin', 'proxy_admin', '{}', '{}', NULL),
                   ('svc-gone', 'internal_user', '{"scim_active": false}', '{}', NULL);
            "#,
        )
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[case::a_member("svc-alice", true, &["svc-direct", "svc-group"], &["svc-direct"], &["svc-direct"])]
    #[case::in_no_team("svc-bob", true, &[], &[], &[])]
    #[case::a_proxy_admin("svc-admin", false, &["svc-direct", "svc-group"], &[], &["svc-direct"])]
    #[case::deactivated("svc-gone", false, &[], &[], &[])]
    #[case::unknown("svc-none", false, &[], &[], &[])]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_person_reaches_what_their_own_unblocked_teams_are_given(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] user_id: &str,
        #[case] usable: bool,
        #[case] team_services: &[&str],
        #[case] person_services: &[&str],
        #[case] stored: &[&str],
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_people_and_teams(&mut tx).await?;
        let (settings, auth) = (raw("{}")?, raw("[]")?);
        for name in ["svc-direct", "svc-hidden"] {
            let service = ServiceDefinition {
                name,
                r#type: "http",
                settings: &settings,
                source: "user",
                auth: &auth,
                how_to_use: "",
                enabled: true,
            };
            assert!(insert_service(&mut *tx, name, &service, None).await?);
        }

        let found = find_person_services(&mut *tx, user_id).await?;

        let mut given = found.team_services.clone();
        given.sort();
        let described: Vec<serde_json::Value> =
            serde_json::from_str(found.stored_services.0.get())?;
        let names: Vec<_> = described
            .iter()
            .filter_map(|service| service["name"].as_str())
            .collect();
        assert_eq!(found.usable, usable);
        assert_eq!(given, team_services);
        assert_eq!(found.person_services, person_services);
        assert_eq!(names, stored);
        Ok(())
    }

    #[rstest]
    #[case::a_member("svc-alice")]
    #[case::in_no_team("svc-bob")]
    #[case::a_proxy_admin("svc-admin")]
    #[case::deactivated("svc-gone")]
    #[case::unknown("svc-none")]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_person_reaches_the_same_services_themselves_as_through_an_agent(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] user_id: &str,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        insert_people_and_teams(&mut tx).await?;

        let themselves = find_person_services(&mut *tx, user_id).await?;
        let mut through_teams = Vec::new();
        for team_id in ["svc-team", "svc-blocked", "svc-other"] {
            let parties = SessionParties {
                agent_id: "svc-agent",
                team_id,
                user_id: Some(user_id),
            };
            let standing = find_session_standing(&mut *tx, parties, None, None).await?;
            assert_eq!(standing.person_usable, themselves.usable);
            assert_eq!(standing.person_services, themselves.person_services);
            if standing.team_usable && standing.person_in_team {
                through_teams.extend(standing.team_services);
            }
        }

        let mut directly = themselves.team_services;
        directly.sort();
        through_teams.sort();
        assert_eq!(directly, through_teams);
        Ok(())
    }
}
