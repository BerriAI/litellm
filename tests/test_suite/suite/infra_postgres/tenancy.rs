//! Tenant and identity tables of `scripts/schema.sql` (§6.1, §9; P1 D35, plan D15, D19, PF10).

mod schema {
    use litellm_infra_postgres::ids::to_uuid;
    use litellm_test_suite::pg::{TestDb, sqlstate};
    use litellm_test_suite::tenant::{
        FixtureIds, TenantFixture, fixture_key_hash, fixture_key_prefix,
    };
    use sqlx::PgPool;
    use sqlx::types::Uuid;
    use ulid::Ulid;

    use crate::support::bounded;

    struct Tenancy {
        _db: TestDb,
        pool: PgPool,
        t: FixtureIds,
    }

    async fn tenancy(case: &str) -> Tenancy {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let t = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        Tenancy { _db: db, pool, t }
    }

    /// One `api_keys` row of the fixture's org and team; every column is explicit so each
    /// case violates exactly the constraint it names.
    struct Key {
        state: &'static str,
        owner_user: Option<Uuid>,
        owner_sa: Option<Uuid>,
        bound_role: Option<&'static str>,
        issued: bool,
        predecessor: Option<Uuid>,
        claim_window: bool,
    }

    impl Key {
        fn active(owner: Uuid) -> Key {
            Key {
                state: "active",
                owner_user: Some(owner),
                owner_sa: None,
                bound_role: None,
                issued: true,
                predecessor: None,
                claim_window: false,
            }
        }

        fn pending(owner: Uuid, predecessor: Uuid) -> Key {
            Key {
                state: "pending_claim",
                issued: false,
                predecessor: Some(predecessor),
                claim_window: true,
                ..Key::active(owner)
            }
        }
    }

    impl Tenancy {
        fn org(&self) -> Uuid {
            to_uuid(self.t.org)
        }

        fn team(&self) -> Uuid {
            to_uuid(self.t.team)
        }

        fn user(&self) -> Uuid {
            to_uuid(self.t.user)
        }

        async fn insert_key(&self, k: &Key) -> Result<Uuid, sqlx::Error> {
            let id = Ulid::new();
            let (hash, prefix) = if k.issued {
                (Some(fixture_key_hash(id)), Some(fixture_key_prefix(id)))
            } else {
                (None, None)
            };
            sqlx::query!(
                "INSERT INTO api_keys (id, org_id, team_id, state, owner_user_id, \
                 owner_service_account_id, bound_role, key_hash, key_prefix, issued_at, \
                 predecessor_key_id, claim_expires_at, lineage_root_id) \
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, CASE WHEN $10 THEN now() END, $11, \
                 CASE WHEN $12 THEN now() + interval '7 days' END, COALESCE($11::uuid, $1::uuid))",
                to_uuid(id),
                self.org(),
                self.team(),
                k.state,
                k.owner_user,
                k.owner_sa,
                k.bound_role,
                hash,
                prefix,
                k.issued,
                k.predecessor,
                k.claim_window
            )
            .execute(&self.pool)
            .await?;
            Ok(to_uuid(id))
        }

        async fn insert_service_account(&self) -> Uuid {
            let id = to_uuid(Ulid::new());
            sqlx::query!(
                "INSERT INTO service_accounts (id, org_id, team_id, name, role, created_by_user_id) \
                 VALUES ($1, $2, $3, 'ci-bot', 'member', $4)",
                id,
                self.org(),
                self.team(),
                self.user()
            )
            .execute(&self.pool)
            .await
            .unwrap();
            id
        }

        async fn insert_project(&self) -> Uuid {
            let id = to_uuid(Ulid::new());
            sqlx::query!(
                "INSERT INTO projects (id, org_id, team_id, name) VALUES ($1, $2, $3, 'p')",
                id,
                self.org(),
                self.team()
            )
            .execute(&self.pool)
            .await
            .unwrap();
            id
        }

        async fn insert_global_group(&self, name: &str) -> Uuid {
            let id = to_uuid(Ulid::new());
            sqlx::query!(
                "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, NULL, $2)",
                id,
                name
            )
            .execute(&self.pool)
            .await
            .unwrap();
            id
        }

        async fn insert_grant(
            &self,
            group: Option<Uuid>,
            org: Option<Uuid>,
            team: Option<Uuid>,
            project: Option<Uuid>,
        ) -> Result<(), sqlx::Error> {
            sqlx::query!(
                "INSERT INTO grants (id, model_group_id, org_id, team_id, project_id, \
                 created_by_user_id) VALUES ($1, $2, $3, $4, $5, $6)",
                to_uuid(Ulid::new()),
                group,
                org,
                team,
                project,
                self.user()
            )
            .execute(&self.pool)
            .await
            .map(|_| ())
        }

        async fn insert_membership(
            &self,
            role: &str,
            team: Option<Uuid>,
            project: Option<Uuid>,
        ) -> Result<(), sqlx::Error> {
            sqlx::query!(
                "INSERT INTO memberships (id, user_id, org_id, team_id, role, project_id) \
                 VALUES ($1, $2, $3, $4, $5, $6)",
                to_uuid(Ulid::new()),
                self.user(),
                self.org(),
                team,
                role,
                project
            )
            .execute(&self.pool)
            .await
            .map(|_| ())
        }
    }

    #[tokio::test]
    async fn issued_key_requires_hash_prefix_and_issued_at() {
        bounded(async {
            let t = tenancy("tenancy_issued_key").await;
            let unissued = Key {
                issued: false,
                ..Key::active(t.user())
            };
            let err = t.insert_key(&unissued).await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"));

            let half = to_uuid(Ulid::new());
            let err = sqlx::query!(
                "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id, key_hash, \
                 issued_at) VALUES ($1, $1, $2, $3, 'active', $4, $5, now())",
                half,
                t.org(),
                t.team(),
                t.user(),
                fixture_key_hash(Ulid::new())
            )
            .execute(&t.pool)
            .await
            .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"));

            t.insert_key(&Key::active(t.user())).await.unwrap();
            let revoked = Key {
                state: "revoked",
                issued: false,
                ..Key::active(t.user())
            };
            t.insert_key(&revoked).await.unwrap();
        })
        .await;
    }

    #[tokio::test]
    async fn one_pending_claim_per_predecessor() {
        bounded(async {
            let t = tenancy("tenancy_one_pending").await;
            let predecessor = to_uuid(t.t.key);
            let first = t
                .insert_key(&Key::pending(t.user(), predecessor))
                .await
                .unwrap();
            let err = t
                .insert_key(&Key::pending(t.user(), predecessor))
                .await
                .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23505"));

            sqlx::query!("UPDATE api_keys SET state = 'expired' WHERE id = $1", first)
                .execute(&t.pool)
                .await
                .unwrap();
            t.insert_key(&Key::pending(t.user(), predecessor))
                .await
                .unwrap();

            let no_predecessor = Key {
                predecessor: None,
                ..Key::pending(t.user(), predecessor)
            };
            let err = t.insert_key(&no_predecessor).await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"));
        })
        .await;
    }

    #[tokio::test]
    async fn predecessor_must_belong_to_the_same_team_and_org() {
        bounded(async {
            let t = tenancy("tenancy_predecessor_tenant").await;
            let other = TenantFixture::insert_org_team_key(&t.pool).await.unwrap();
            let foreign = to_uuid(other.key);
            let err = t
                .insert_key(&Key::pending(t.user(), foreign))
                .await
                .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23503"));

            let second_team = to_uuid(Ulid::new());
            sqlx::query!(
                "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 'second')",
                second_team,
                t.org()
            )
            .execute(&t.pool)
            .await
            .unwrap();
            let other_team_key = to_uuid(Ulid::new());
            sqlx::query!(
                "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id) \
                 VALUES ($1, $1, $2, $3, 'revoked', $4)",
                other_team_key,
                t.org(),
                second_team,
                t.user()
            )
            .execute(&t.pool)
            .await
            .unwrap();
            let err = t
                .insert_key(&Key::pending(t.user(), other_team_key))
                .await
                .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23503"));

            t.insert_key(&Key::pending(t.user(), to_uuid(t.t.key)))
                .await
                .unwrap();
        })
        .await;
    }

    #[tokio::test]
    async fn key_has_exactly_one_owner() {
        bounded(async {
            let t = tenancy("tenancy_key_owner").await;
            let ownerless = Key {
                owner_user: None,
                ..Key::active(t.user())
            };
            let err = t.insert_key(&ownerless).await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"));

            let sa = t.insert_service_account().await;
            let both = Key {
                owner_sa: Some(sa),
                bound_role: Some("member"),
                ..Key::active(t.user())
            };
            let err = t.insert_key(&both).await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"));
        })
        .await;
    }

    #[tokio::test]
    async fn service_account_key_binds_a_role() {
        bounded(async {
            let t = tenancy("tenancy_sa_key_role").await;
            let sa = t.insert_service_account().await;
            let unbound = Key {
                owner_user: None,
                owner_sa: Some(sa),
                ..Key::active(t.user())
            };
            let err = t.insert_key(&unbound).await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"));

            let user_key_with_role = Key {
                bound_role: Some("member"),
                ..Key::active(t.user())
            };
            let err = t.insert_key(&user_key_with_role).await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23514"));

            let bound = Key {
                bound_role: Some("member"),
                ..unbound
            };
            t.insert_key(&bound).await.unwrap();
        })
        .await;
    }

    #[tokio::test]
    async fn grant_references_exactly_one_resource_and_grantee() {
        bounded(async {
            let t = tenancy("tenancy_grant_shape").await;
            let group = t.insert_global_group("gpt-4o").await;
            let project = t.insert_project().await;
            for (resource, org, team, proj) in [
                (None, Some(t.org()), None, None),
                (Some(group), None, None, None),
                (Some(group), Some(t.org()), Some(t.team()), None),
                (Some(group), None, Some(t.team()), Some(project)),
            ] {
                let err = t.insert_grant(resource, org, team, proj).await.unwrap_err();
                assert_eq!(
                    sqlstate(err).as_deref(),
                    Some("23514"),
                    "{resource:?} {org:?} {team:?} {proj:?}"
                );
            }
            t.insert_grant(Some(group), Some(t.org()), None, None)
                .await
                .unwrap();
            t.insert_grant(Some(group), None, Some(t.team()), None)
                .await
                .unwrap();
            t.insert_grant(Some(group), None, None, Some(project))
                .await
                .unwrap();
            let err = t
                .insert_grant(Some(group), Some(t.org()), None, None)
                .await
                .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23505"));
        })
        .await;
    }

    #[tokio::test]
    async fn org_insert_creates_quota_and_revision_rows() {
        bounded(async {
            let t = tenancy("tenancy_org_quota").await;
            let org = to_uuid(Ulid::new());
            sqlx::query!(
                "INSERT INTO organizations (id, name) VALUES ($1, 'quota-org')",
                org
            )
            .execute(&t.pool)
            .await
            .unwrap();
            let used =
                sqlx::query_scalar!("SELECT used FROM org_end_user_quota WHERE org_id = $1", org)
                    .fetch_all(&t.pool)
                    .await
                    .unwrap();
            assert_eq!(used, vec![0]);
            let revisions = sqlx::query_scalar!(
                "SELECT revision FROM config_revision WHERE org_id = $1",
                org
            )
            .fetch_all(&t.pool)
            .await
            .unwrap();
            assert_eq!(revisions, vec![0]);
            let cap = sqlx::query!(
                "SELECT end_user_cap, end_user_auto_create, is_system FROM organizations \
                 WHERE id = $1",
                org
            )
            .fetch_one(&t.pool)
            .await
            .unwrap();
            assert_eq!(
                (cap.end_user_cap, cap.end_user_auto_create, cap.is_system),
                (100_000, true, false)
            );
        })
        .await;
    }

    #[tokio::test]
    async fn membership_role_shape() {
        bounded(async {
            let t = tenancy("tenancy_membership_shape").await;
            let project = t.insert_project().await;
            for (role, team, proj) in [
                ("org_admin", Some(t.team()), None),
                ("member", None, None),
                ("project_admin", Some(t.team()), None),
                ("member", Some(t.team()), Some(project)),
            ] {
                let err = t.insert_membership(role, team, proj).await.unwrap_err();
                assert_eq!(
                    sqlstate(err).as_deref(),
                    Some("23514"),
                    "{role} {team:?} {proj:?}"
                );
            }
            t.insert_membership("org_admin", None, None).await.unwrap();
            t.insert_membership("member", Some(t.team()), None)
                .await
                .unwrap();
            t.insert_membership("project_admin", Some(t.team()), Some(project))
                .await
                .unwrap();
            let err = t
                .insert_membership("member", Some(t.team()), None)
                .await
                .unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23505"));
        })
        .await;
    }

    #[tokio::test]
    async fn key_project_must_belong_to_the_key_team() {
        bounded(async {
            let t = tenancy("tenancy_key_project").await;
            let other = TenantFixture::insert_org_team_key(&t.pool).await.unwrap();
            let foreign_project = to_uuid(Ulid::new());
            sqlx::query!(
                "INSERT INTO projects (id, org_id, team_id, name) VALUES ($1, $2, $3, 'p')",
                foreign_project,
                to_uuid(other.org),
                to_uuid(other.team)
            )
            .execute(&t.pool)
            .await
            .unwrap();
            let own_project = t.insert_project().await;
            for (project, expected) in [(foreign_project, Some("23503")), (own_project, None)] {
                let id = Ulid::new();
                let res = sqlx::query!(
                    "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, project_id, state, owner_user_id, \
                     key_hash, key_prefix, issued_at) \
                     VALUES ($1, $1, $2, $3, $4, 'active', $5, $6, $7, now())",
                    to_uuid(id),
                    t.org(),
                    t.team(),
                    project,
                    t.user(),
                    fixture_key_hash(id),
                    fixture_key_prefix(id)
                )
                .execute(&t.pool)
                .await;
                assert_eq!(res.err().and_then(sqlstate).as_deref(), expected);
            }
        })
        .await;
    }

    #[tokio::test]
    async fn user_email_is_unique_case_insensitively_among_live_users() {
        bounded(async {
            let t = tenancy("tenancy_user_email").await;
            let insert = |email: &'static str| {
                let pool = t.pool.clone();
                async move {
                    sqlx::query!(
                        "INSERT INTO users (id, email) VALUES ($1, $2)",
                        to_uuid(Ulid::new()),
                        email
                    )
                    .execute(&pool)
                    .await
                }
            };
            insert("Alice@Example.test").await.unwrap();
            let err = insert("alice@example.TEST").await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23505"));
            sqlx::query!(
                "UPDATE users SET deleted_at = now() WHERE lower(email) = 'alice@example.test'"
            )
            .execute(&t.pool)
            .await
            .unwrap();
            insert("alice@example.test").await.unwrap();
        })
        .await;
    }

    #[tokio::test]
    async fn tag_names_are_unique_per_org_among_live_tags() {
        bounded(async {
            let t = tenancy("tenancy_tag_names").await;
            let other = TenantFixture::insert_org_team_key(&t.pool).await.unwrap();
            let insert = |org: Uuid| {
                let pool = t.pool.clone();
                async move {
                    sqlx::query!(
                        "INSERT INTO tags (id, org_id, name) VALUES ($1, $2, 'prod')",
                        to_uuid(Ulid::new()),
                        org
                    )
                    .execute(&pool)
                    .await
                }
            };
            insert(t.org()).await.unwrap();
            let err = insert(t.org()).await.unwrap_err();
            assert_eq!(sqlstate(err).as_deref(), Some("23505"));
            insert(to_uuid(other.org)).await.unwrap();
            sqlx::query!(
                "UPDATE tags SET deleted_at = now() WHERE org_id = $1",
                t.org()
            )
            .execute(&t.pool)
            .await
            .unwrap();
            insert(t.org()).await.unwrap();
        })
        .await;
    }

    #[tokio::test]
    async fn end_user_external_id_is_1_to_512_characters() {
        bounded(async {
            let t = tenancy("tenancy_end_user_external_id").await;
            for (external_id, expected) in [
                (String::new(), Some("23514")),
                ("x".repeat(513), Some("23514")),
                ("x".repeat(512), None),
                ("y".to_owned(), None),
            ] {
                let res = sqlx::query!(
                    "INSERT INTO end_users (id, org_id, external_id) VALUES ($1, $2, $3)",
                    to_uuid(Ulid::new()),
                    t.org(),
                    external_id
                )
                .execute(&t.pool)
                .await;
                assert_eq!(
                    res.err().and_then(sqlstate).as_deref(),
                    expected,
                    "length {}",
                    external_id.len()
                );
            }
        })
        .await;
    }

    #[tokio::test]
    async fn team_ptu_share_is_in_zero_exclusive_to_one() {
        bounded(async {
            let t = tenancy("tenancy_ptu_share").await;
            for (share, expected) in [
                ("0", Some("23514")),
                ("-0.1", Some("23514")),
                ("1.01", Some("23514")),
                ("0.01", None),
                ("1", None),
            ] {
                let res = sqlx::query!(
                    "INSERT INTO teams (id, org_id, name, ptu_share) VALUES ($1, $2, $3, $4::numeric)",
                    to_uuid(Ulid::new()),
                    t.org(),
                    format!("ptu-{share}"),
                    rust_decimal::Decimal::from_str_exact(share).unwrap()
                )
                .execute(&t.pool)
                .await;
                assert_eq!(res.err().and_then(sqlstate).as_deref(), expected, "{share}");
            }
        })
        .await;
    }
}
