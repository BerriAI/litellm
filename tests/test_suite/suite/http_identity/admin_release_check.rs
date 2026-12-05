//! The latest-release check (design §8.23.17, ruling 53): off until `settings/release-check`
//! turns it on, the two documents come from configuration, and the counts cover the whole minor
//! line. The documents are canned at the vendor boundary (`RemoteDocument`).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use http::{Method, StatusCode};
use litellm_app::admin::release_check::{
    Bucket, LatestRelease, ReleaseCheck, ReleaseSources, bullet_bucket, latest_feed_entry,
    summarize,
};
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_ports::admin::{RemoteDocument, RemoteDocumentError};
use litellm_ports::settings::SettingsRepo;
use serde_json::json;

use super::admin_identity::AdminRig;
use super::{Base, Req, audit, body_json};

const FEED_BASE: &str = "https://docs.example.test/release_notes/";

const FEED: &str = r#"<?xml version="1.0"?>
<rss version="2.0"><channel><title>Release notes</title>
<item><title>v1.79.4</title><link>https://docs.example.test/release_notes/v1.79.4/</link></item>
<item><title>v1.80.2</title><link>https://docs.example.test/release_notes/v1.80.2/</link></item>
<item><title>rc</title><link>https://docs.example.test/release_notes/v1.81.0-rc.1/</link></item>
<item><title>elsewhere</title><link>https://elsewhere.example.test/release_notes/v9.9.9/</link></item>
</channel></rss>"#;

const RELEASES: &str = r###"[
  {"tag_name": "v1.80.2", "html_url": "https://releases.example.test/v1.80.2", "prerelease": false, "draft": false,
   "body": "## What's Changed\n* feat(ui): add a banner by @a\n* fix: a crash by @b\n* docs: a typo\n* @newbie made their first contribution in #1\n"},
  {"tag_name": "v1.80.1", "html_url": "https://releases.example.test/v1.80.1", "prerelease": true, "draft": false,
   "body": "* feat: never counted\n"},
  {"tag_name": "v1.80.0", "html_url": "https://releases.example.test/v1.80.0", "prerelease": false, "draft": false,
   "body": "* Fix!: an old bug\r\n* chore(deps): bump\r\n* a plain change\r\n"},
  {"tag_name": "v1.79.4", "html_url": "https://releases.example.test/v1.79.4", "prerelease": false, "draft": false,
   "body": "* feat: another minor line\n"}
]"###;

fn expected() -> LatestRelease {
    LatestRelease {
        version: "1.80.2".to_owned(),
        new_features: 1,
        bug_fixes: 2,
        other_updates: 3,
        release_url: "https://docs.example.test/release_notes/v1.80.2/".to_owned(),
    }
}

/// A document that answers `answer` and counts its fetches.
pub(super) struct CannedDocument {
    answer: Result<&'static str, &'static str>,
    calls: Arc<AtomicUsize>,
}

impl RemoteDocument for CannedDocument {
    async fn fetch(&self) -> Result<Vec<u8>, RemoteDocumentError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.answer
            .map(|text| text.as_bytes().to_vec())
            .map_err(|reason| RemoteDocumentError(reason.to_owned()))
    }
}

fn sources(
    feed: Result<&'static str, &'static str>,
    notes: Result<&'static str, &'static str>,
) -> (ReleaseSources<CannedDocument>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let document = |answer| CannedDocument {
        answer,
        calls: Arc::clone(&calls),
    };
    (
        ReleaseSources {
            feed_base: FEED_BASE.to_owned(),
            feed: document(feed),
            notes: document(notes),
        },
        calls,
    )
}

/// The documents the admin rig's check reads.
pub(super) fn canned_sources() -> ReleaseSources<CannedDocument> {
    sources(Ok(FEED), Ok(RELEASES)).0
}

async fn switch(base: &Base, enabled: bool, version: Option<u64>) {
    PgSettingsRepo::new(&base.pools)
        .put(
            &audit(),
            "release-check",
            None,
            None,
            &json!({"enabled": enabled}),
            version,
            false,
        )
        .await
        .unwrap();
}

#[test]
fn bullets_count_by_their_conventional_prefix_and_new_contributor_lines_do_not_count() {
    for (line, bucket) in [
        ("* feat: a", Some(Bucket::NewFeatures)),
        ("* FEAT(scope): a", Some(Bucket::NewFeatures)),
        ("* fix!: a", Some(Bucket::BugFixes)),
        ("* fix(api)!: a", Some(Bucket::BugFixes)),
        ("* docs: a", Some(Bucket::OtherUpdates)),
        ("* a plain change", Some(Bucket::OtherUpdates)),
        ("* feat:  two spaces", Some(Bucket::OtherUpdates)),
        ("* feat(open: a", Some(Bucket::OtherUpdates)),
        (
            "* @x made their first contributions",
            Some(Bucket::OtherUpdates),
        ),
        ("* @x made their first contribution in #1", None),
        ("*feat: no space", None),
        ("* ", None),
        ("- feat: a dash", None),
        ("## What's Changed", None),
    ] {
        assert_eq!(bullet_bucket(line), bucket, "{line}");
    }
}

#[test]
fn the_feed_names_its_highest_stable_page_and_ignores_candidates_and_other_origins() {
    assert_eq!(
        latest_feed_entry(FEED, FEED_BASE),
        Some((
            (1, 80, 2),
            "https://docs.example.test/release_notes/v1.80.2/".to_owned()
        ))
    );
    assert_eq!(latest_feed_entry(FEED, "https://other.example.test/"), None);
    assert_eq!(
        latest_feed_entry("<rss><channel></channel></rss>", FEED_BASE),
        None
    );
    assert_eq!(latest_feed_entry("not a feed", FEED_BASE), None);
}

#[test]
fn the_minor_line_needs_the_latest_tag_and_skips_unpublished_patches() {
    let url = "https://docs.example.test/release_notes/v1.80.2/".to_owned();
    assert_eq!(
        summarize((1, 80, 2), url.clone(), RELEASES.as_bytes()),
        Ok(expected())
    );
    assert!(summarize((1, 80, 3), url.clone(), RELEASES.as_bytes()).is_err());
    assert!(summarize((1, 80, 2), url, b"{}").is_err());
}

#[tokio::test]
async fn a_check_that_is_off_never_fetches_and_turning_it_off_answers_null_at_once() {
    let base = Base::new("release_check_off").await;
    let (sources, calls) = sources(Ok(FEED), Ok(RELEASES));
    let check = ReleaseCheck::new(PgSettingsRepo::new(&base.pools), Some(sources));
    assert_eq!(check.latest_release().await.unwrap(), None);
    switch(&base, false, None).await;
    assert_eq!(check.latest_release().await.unwrap(), None);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "an off check never connects"
    );
    switch(&base, true, Some(1)).await;
    assert_eq!(check.latest_release().await.unwrap(), Some(expected()));
    assert_eq!(check.latest_release().await.unwrap(), Some(expected()));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "one feed and one list, then the cache"
    );
    switch(&base, false, Some(2)).await;
    assert_eq!(check.latest_release().await.unwrap(), None);
}

#[tokio::test]
async fn an_unavailable_feed_answers_null_and_is_not_asked_again_within_the_window() {
    let base = Base::new("release_check_unavailable").await;
    switch(&base, true, None).await;
    let (sources, calls) = sources(Err("connection refused"), Ok(RELEASES));
    let check = ReleaseCheck::new(PgSettingsRepo::new(&base.pools), Some(sources));
    assert_eq!(check.latest_release().await.unwrap(), None);
    assert_eq!(check.latest_release().await.unwrap(), None);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let unconfigured: ReleaseCheck<_, CannedDocument> =
        ReleaseCheck::new(PgSettingsRepo::new(&base.pools), None);
    assert_eq!(unconfigured.latest_release().await.unwrap(), None);
}

#[tokio::test]
async fn latest_release_is_unauthorized_without_a_credential_and_null_while_the_check_is_off() {
    let rig = AdminRig::new("release_check_route_off").await;
    rig.bootstrap().await;
    let uri = "/admin/v1/system/latest-release";
    assert_eq!(
        Req::get(uri).send(&rig.app).await.status(),
        StatusCode::UNAUTHORIZED
    );
    let resp = rig.key(Method::GET, uri).send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_json(resp).await, json!({"release": null}));
}

#[tokio::test]
async fn latest_release_counts_the_whole_minor_line_once_the_check_is_on() {
    let rig = AdminRig::new("release_check_route_on").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let on = admin
        .write(Method::PUT, "/admin/v1/settings/release-check")
        .json(&json!({"enabled": true}))
        .send(&rig.app)
        .await;
    assert_eq!(on.status(), StatusCode::OK);
    let resp = admin
        .get("/admin/v1/system/latest-release")
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        body_json(resp).await,
        json!({"release": {
            "version": "1.80.2",
            "new_features": 1,
            "bug_fixes": 2,
            "other_updates": 3,
            "release_url": "https://docs.example.test/release_notes/v1.80.2/",
        }})
    );
}
