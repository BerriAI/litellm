//! Local skills and their public discovery over HTTP (plan P9 Task 17, design §8.23.4): the
//! interception layer in front of the managed-resource routes, and the unauthenticated routes
//! with their cache header and per-IP throttle.
//!
//! D2 exception: the embedder of the skill service is a typed stand-in that answers one fixed
//! vector. The router is the real one over the pipeline rig, real PostgreSQL, real Redis and the
//! real authenticator.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::BoxFuture;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::skills_local::{PublicSkillsApi, attach, public_router};
use litellm_app::UlidGen;
use litellm_app::platform::skills::{
    SkillDeps, SkillEdge, SkillService, SkillsGate, SkillsThrottle,
};
use litellm_app::router::smart::Embedder;
use litellm_app::secrets::TeamSealer;
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent};
use litellm_infra_documents::ZipInspector;
use litellm_infra_postgres::agents::PgSearchModels;
use litellm_infra_postgres::blobs::PgBlobStore;
use litellm_infra_postgres::skills::PgSkillRepo;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::secrets::KekId;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::json;

use super::inference::{Site, json_of, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::infra_documents::zip::plain_zip;
use crate::support::bounded;

struct Fixed;

impl Embedder for Fixed {
    fn embed<'a>(
        &'a self,
        _: &'a SubCallParent,
        _: &'a str,
        texts: Vec<String>,
        _: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async move {
            Ok(EmbedReply {
                vectors: texts.iter().map(|_| vec![1.0, 0.0]).collect(),
                tokens_in: 1,
            })
        })
    }
}

fn edge(site: &Site) -> Arc<dyn SkillEdge> {
    let mut material = [0u8; 32];
    OsRng.fill_bytes(&mut material);
    let ring = KeyRing::from_material(
        KekId("responses-kek".to_owned()),
        SecretValue::new(STANDARD.encode(material)),
    )
    .unwrap();
    let sealer = TeamSealer::new(
        ring,
        PgTeamDekRepo::new(site.rig.pools()),
        site.rig.services().snapshot.clone(),
        Duration::from_secs(60),
        16,
    );
    Arc::new(SkillService::new(
        SkillDeps {
            repo: PgSkillRepo::new(site.rig.pools()),
            blobs: PgBlobStore::new(site.rig.pools(), sealer),
            inspector: ZipInspector,
            embedder: Fixed,
            models: PgSearchModels::new(site.rig.pools()),
            ids: UlidGen,
        },
        site.rig.services().snapshot.clone(),
        Duration::from_secs(30),
    ))
}

const BOUNDARY: &str = "----skills-test-boundary";

fn multipart(fields: &[(&str, &str)], file: &[u8]) -> Body {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"skill.zip\"\r\nContent-Type: application/zip\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    Body::from(body)
}

fn upload(path: &str, key: &str, name: &str, file: &[u8]) -> Request<Body> {
    let mut req = request(
        "POST",
        path,
        Some(key),
        multipart(&[("name", name), ("display_title", "Title")], file),
    );
    req.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_str(&format!("multipart/form-data; boundary={BOUNDARY}"))
            .unwrap(),
    );
    req
}

const LOCAL: &str = "custom_llm_provider=litellm_proxy";

async fn skill_rows(site: &Site) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM skills"#)
        .fetch_one(site.rig.pg())
        .await
        .unwrap()
}

fn app_of(site: &Site, edge: Arc<dyn SkillEdge>) -> Router {
    attach(site.app.clone(), edge)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_local_selector_serves_the_gateway_and_every_other_request_falls_through() {
    bounded(async {
        let site = Site::open("http_skills_local", Setup::default(), 100).await;
        let app = app_of(&site, edge(&site));
        let key = site.key().to_owned();
        let archive = plain_zip(&[("SKILL.md", b"# hello"), ("run.txt", b"run")]);

        let anonymous = request("GET", &format!("/v1/skills?{LOCAL}"), None, Body::empty());
        assert_eq!(send(&app, anonymous).await.0, StatusCode::UNAUTHORIZED);

        let (status, _, body) = send(
            &app,
            upload(&format!("/v1/skills?{LOCAL}"), &key, "hello", &archive),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let created = json_of(&body);
        let id = created["id"].as_str().unwrap().to_owned();
        assert!(id.starts_with("litellm_skill_"));
        assert_eq!(created["display_title"], "Title");
        assert_eq!(created["visibility"], "private");

        for prefix in ["/v1", "", "/openai/v1"] {
            let (status, _, body) = send(
                &app,
                request(
                    "GET",
                    &format!("{prefix}/skills?{LOCAL}"),
                    Some(&key),
                    Body::empty(),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{prefix}");
            assert_eq!(json_of(&body)["data"].as_array().unwrap().len(), 1);
        }
        let (status, _, body) = send(
            &app,
            request(
                "GET",
                &format!("/v1/skills/{id}?{LOCAL}"),
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(
            (status, json_of(&body)["name"].clone()),
            (StatusCode::OK, json!("hello"))
        );

        let (status, headers, body) = send(
            &app,
            request(
                "GET",
                &format!("/v1/skills/{id}/archive?{LOCAL}"),
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "application/zip");
        assert_eq!(body.as_ref(), archive.as_slice());

        let visibility = |who: &str| {
            let mut req = request(
                "POST",
                &format!("/v1/skills/{id}/visibility?{LOCAL}"),
                Some(who),
                Body::from(json!({"visibility": "public"}).to_string()),
            );
            req.headers_mut().insert(
                header::CONTENT_TYPE,
                header::HeaderValue::from_static("application/json"),
            );
            req
        };
        assert_eq!(
            send(&app, visibility(&key)).await.0,
            StatusCode::FORBIDDEN,
            "an owner cannot publish its own skill"
        );

        let (status, _, _) = send(
            &app,
            request(
                "GET",
                &format!("/v1/skills/litellm_skill_01ARZ3NDEKTSV4RRFFQ69G5FAV?{LOCAL}"),
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _, _) = send(
            &app,
            request(
                "GET",
                &format!("/v1/skills/not-an-id?{LOCAL}"),
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, _, _) = send(
            &app,
            request(
                "DELETE",
                &format!("/v1/skills/{id}?{LOCAL}"),
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(skill_rows_live(&site).await, 0);
        site.close().await;
    })
    .await;
}

async fn skill_rows_live(site: &Site) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM skills WHERE deleted_at IS NULL"#)
        .fetch_one(site.rig.pg())
        .await
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn anthropic_provider_requests_are_not_handled_locally() {
    bounded(async {
        let site = Site::open("http_skills_anthropic", Setup::default(), 100).await;
        let app = app_of(&site, edge(&site));
        let key = site.key().to_owned();
        let archive = plain_zip(&[("SKILL.md", b"# hello")]);
        for selector in [
            "custom_llm_provider=anthropic",
            "custom_llm_provider=litellm_proxy_x",
            "",
        ] {
            let path = format!("/v1/skills?{selector}");
            let (status, _, body) = send(&app, upload(&path, &key, "foreign", &archive)).await;
            assert_ne!(status, StatusCode::OK, "{selector}");
            let (status, _, listed) =
                send(&app, request("GET", &path, Some(&key), Body::empty())).await;
            let text = String::from_utf8_lossy(&listed);
            assert!(
                status != StatusCode::OK || text.contains("\"object\":\"list\""),
                "{selector}: the local route answered a request that did not select it: {text} {body:?}"
            );
        }
        assert_eq!(skill_rows(&site).await, 0, "nothing was stored locally");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn upload_errors_are_the_documented_statuses() {
    bounded(async {
        let site = Site::open("http_skills_errors", Setup::default(), 100).await;
        let app = app_of(&site, edge(&site));
        let key = site.key().to_owned();
        let path = format!("/v1/skills?{LOCAL}");
        let (status, _, body) = send(&app, upload(&path, &key, "bad", b"not a zip")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&body)["error"]["code"], "invalid_archive");
        let empty = plain_zip(&[("notes.txt", b"x")]);
        let (status, _, body) = send(&app, upload(&path, &key, "bare", &empty)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&body)["error"]["code"], "missing_skill_content");
        let good = plain_zip(&[("SKILL.md", b"s")]);
        assert_eq!(
            send(&app, upload(&path, &key, "twin", &good)).await.0,
            StatusCode::OK
        );
        let (status, _, body) = send(&app, upload(&path, &key, "twin", &good)).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(json_of(&body)["error"]["code"], "skill_name_taken");
        let mut plain_body = request("POST", &path, Some(&key), Body::from("{}"));
        plain_body.headers_mut().insert(
            header::CONTENT_TYPE,
            header::HeaderValue::from_static("application/json"),
        );
        assert_eq!(send(&app, plain_body).await.0, StatusCode::BAD_REQUEST);
        let (status, _, _) = send(&app, request("PUT", &path, Some(&key), Body::empty())).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        let (status, _, body) = send(
            &app,
            request(
                "GET",
                &format!("/v1/skills?{LOCAL}&query=x&top_k=0"),
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&body)["error"]["code"], "invalid_top_k");
        let (status, _, body) = send(
            &app,
            request(
                "GET",
                &format!("/v1/skills?{LOCAL}&query=x"),
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&body)["error"]["code"], "search_not_configured");
        site.close().await;
    })
    .await;
}

fn public_app(site: &Site, per_minute: u64, edge: Arc<dyn SkillEdge>) -> Router {
    let gate: Arc<dyn SkillsGate> = Arc::new(SkillsThrottle::new(site.rig.limiter(), per_minute));
    public_router(PublicSkillsApi {
        edge,
        gate,
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
    })
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_public_index_lists_what_is_published_and_serves_only_listed_archives() {
    bounded(async {
        let site = Site::open("http_skills_public", Setup::default(), 100).await;
        let shared = edge(&site);
        let local = app_of(&site, Arc::clone(&shared));
        let public = public_app(&site, 100, shared);
        let key = site.key().to_owned();
        let archive = plain_zip(&[("SKILL.md", b"# hello")]);
        let (_, _, body) = send(
            &local,
            upload(&format!("/v1/skills?{LOCAL}"), &key, "shared", &archive),
        )
        .await;
        let id = json_of(&body)["id"].as_str().unwrap().to_owned();
        let org: String = sqlx::query_scalar!(
            "SELECT o.name FROM organizations o JOIN skills s ON s.owner_org = o.id LIMIT 1"
        )
        .fetch_one(site.rig.pg())
        .await
        .unwrap();
        let index = format!("/.well-known/skills/index.json?org={org}");
        let zip = format!("/.well-known/skills/{id}.zip");

        let (status, _, _) = send(&public, request("GET", &zip, None, Body::empty())).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "private");
        sqlx::query!("UPDATE skills SET visibility = 'public'")
            .execute(site.rig.pg())
            .await
            .unwrap();
        let (status, _, _) = send(&public, request("GET", &zip, None, Body::empty())).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "the organization does not publish an index"
        );
        sqlx::query!(
            "UPDATE organizations SET public_skills_index = true WHERE name = $1",
            org
        )
        .execute(site.rig.pg())
        .await
        .unwrap();

        let (status, headers, body) =
            send(&public, request("GET", &index, None, Body::empty())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CACHE_CONTROL], "max-age=3600");
        let listed = json_of(&body);
        assert_eq!(listed["skills"].as_array().unwrap().len(), 1);
        assert_eq!(listed["skills"][0]["archive"], zip);
        let alias = format!("/.well-known/agent-skills/index.json?org={org}");
        let (status, headers, again) =
            send(&public, request("GET", &alias, None, Body::empty())).await;
        assert_eq!(status, StatusCode::OK, "the second discovery path");
        assert_eq!(headers[header::CACHE_CONTROL], "max-age=3600");
        assert_eq!(json_of(&again), listed, "both paths list the same index");
        let (_, _, global) = send(
            &public,
            request("GET", "/.well-known/skills/index.json", None, Body::empty()),
        )
        .await;
        assert!(json_of(&global)["skills"].as_array().unwrap().is_empty());

        let (status, headers, body) =
            send(&public, request("GET", &zip, None, Body::empty())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CACHE_CONTROL], "max-age=3600");
        assert_eq!(body.as_ref(), archive.as_slice());
        let (status, _, _) = send(
            &public,
            request(
                "GET",
                "/.well-known/skills/nonsense.zip",
                None,
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM skills WHERE visibility = 'public'"#
            )
            .fetch_one(site.rig.pg())
            .await
            .unwrap(),
            1
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_public_routes_are_throttled_per_ip_and_fail_closed() {
    bounded(async {
        let site = Site::open("http_skills_throttle", Setup::default(), 100).await;
        let public = public_app(&site, 3, edge(&site));
        let index = "/.well-known/skills/index.json";
        for _ in 0..3 {
            let (status, _, _) = send(&public, request("GET", index, None, Body::empty())).await;
            assert_eq!(status, StatusCode::OK);
        }
        let (status, headers, _) = send(&public, request("GET", index, None, Body::empty())).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert!(headers.contains_key(header::RETRY_AFTER));
        let (status, _, _) = send(
            &public,
            request(
                "GET",
                "/.well-known/skills/nonsense.zip",
                None,
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "the archive route shares the counter"
        );
        let without_peer = Request::builder()
            .method("GET")
            .uri(index)
            .body(Body::empty())
            .unwrap();
        let (status, _, _) = send(&public, without_peer).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        site.close().await;
    })
    .await;
}
