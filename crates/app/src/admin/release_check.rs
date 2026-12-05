//! The latest-release check behind `GET /admin/v1/system/latest-release` (design §8.23.17, ruling
//! 53). It is off until `settings/release-check` turns it on, and the documents it reads are the
//! two bootstrap `[public_catalog]` URLs: the release-notes RSS feed names the newest stable
//! version, the release list holds the notes of that minor line. Nothing a request or a setting
//! carries decides where it connects. A feed that cannot be read answers no release, never an
//! error: the console then shows no banner.

use std::future::Future;
use std::time::{Duration, Instant};

use litellm_domain::admin::settings::ReleaseCheckSettings;
use litellm_ports::admin::RemoteDocument;
use litellm_ports::settings::SettingsRepo;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use super::failure::AdminFailure;
use super::public_catalog::{element_text, elements};

/// How long a computed release stays cached.
pub const RELEASE_TTL: Duration = Duration::from_secs(3600);
/// How long an unavailable answer stays cached, so a feed that is down is asked about rarely.
pub const UNAVAILABLE_TTL: Duration = Duration::from_secs(300);

/// The settings namespace of the switch.
const NAMESPACE: &str = "release-check";

/// The two configured documents. `feed_base` is the feed URL without its trailing `rss.xml`: a
/// release page of the feed is `<feed_base>v{major}.{minor}.{patch}/`.
pub struct ReleaseSources<D> {
    pub feed_base: String,
    pub feed: D,
    pub notes: D,
}

/// The newest stable release and the bullet counts of its whole minor line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LatestRelease {
    pub version: String,
    pub new_features: u64,
    pub bug_fixes: u64,
    pub other_updates: u64,
    pub release_url: String,
}

/// Which count a release-note bullet adds to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bucket {
    NewFeatures,
    BugFixes,
    OtherUpdates,
}

type Version = (u64, u64, u64);

/// The letters of a conventional-commit prefix `type(scope)!: x` at the start of `text`, when a
/// non-space character follows the `: `.
fn conventional_prefix(text: &str) -> Option<&str> {
    let letters = text
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(text.len());
    if letters == 0 {
        return None;
    }
    let mut rest = &text[letters..];
    if let Some(scope) = rest.strip_prefix('(') {
        rest = &scope[scope.find(')')? + 1..];
    }
    rest = rest.strip_prefix('!').unwrap_or(rest);
    let after = rest.strip_prefix(':')?;
    let mut chars = after.chars();
    let gap = chars.next().is_some_and(char::is_whitespace);
    let word = chars.next().is_some_and(|c| !c.is_whitespace());
    (gap && word).then(|| &text[..letters])
}

/// Whether `text` (a bullet without its `* `) is GitHub's `@handle made their first contribution`.
fn new_contributor(text: &str) -> bool {
    let Some(handle) = text.strip_prefix('@') else {
        return false;
    };
    let end = handle.find(char::is_whitespace).unwrap_or(handle.len());
    end > 0
        && handle[end..]
            .strip_prefix(" made their first contribution")
            .is_some_and(|tail| {
                !tail
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_')
            })
}

/// The bucket of one release-note line: a `* ` bullet counts by its conventional-commit prefix
/// (`feat`, `fix`, anything else or none), a new-contributor line and any other line do not.
pub fn bullet_bucket(line: &str) -> Option<Bucket> {
    let after_star = line.strip_prefix('*')?;
    let text = after_star.trim_start();
    if text.len() == after_star.len() || text.is_empty() || new_contributor(text) {
        return None;
    }
    Some(
        match conventional_prefix(text).map(str::to_ascii_lowercase) {
            Some(prefix) if prefix == "feat" => Bucket::NewFeatures,
            Some(prefix) if prefix == "fix" => Bucket::BugFixes,
            _ => Bucket::OtherUpdates,
        },
    )
}

/// The version of a feed link `<base>v{major}.{minor}.{patch}/...`; release candidates and other
/// links have none.
fn feed_version(link: &str, base: &str) -> Option<Version> {
    let rest = link.strip_prefix(base)?.strip_prefix('v')?;
    let (version, _) = rest.split_once('/')?;
    let mut parts = version.split('.').map(|part| {
        (!part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
            .then(|| part.parse::<u64>().ok())
            .flatten()
    });
    let parsed = (parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then_some(parsed)
}

/// The highest stable release page of the feed and its link.
pub fn latest_feed_entry(xml: &str, base: &str) -> Option<(Version, String)> {
    let channel = elements(xml, "channel").into_iter().next()?;
    elements(channel, "item")
        .into_iter()
        .filter_map(|item| elements(item, "link").into_iter().next().map(element_text))
        .filter_map(|link| feed_version(&link, base).map(|version| (version, link)))
        .max_by_key(|(version, _)| *version)
}

#[derive(Deserialize)]
struct ListedRelease {
    tag_name: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    draft: bool,
}

/// The release of `version` with the counts of its minor line: the latest tag must be listed, an
/// earlier patch counts when it was published as a stable release and is skipped otherwise.
pub fn summarize(
    version: Version,
    release_url: String,
    release_list: &[u8],
) -> Result<LatestRelease, &'static str> {
    let releases: Vec<ListedRelease> =
        serde_json::from_slice(release_list).map_err(|_| "the release list is not a list")?;
    let (major, minor, patch) = version;
    let tag = |p: u64| format!("v{major}.{minor}.{p}");
    let latest_tag = tag(patch);
    let latest = releases
        .iter()
        .find(|release| release.tag_name == latest_tag)
        .ok_or("the release list lacks the latest release")?;
    let earlier = (0..patch).filter_map(|p| {
        let wanted = tag(p);
        releases
            .iter()
            .find(|release| release.tag_name == wanted && !release.draft && !release.prerelease)
    });
    let mut summary = LatestRelease {
        version: latest_tag.trim_start_matches('v').to_owned(),
        new_features: 0,
        bug_fixes: 0,
        other_updates: 0,
        release_url,
    };
    for release in std::iter::once(latest).chain(earlier) {
        for line in release.body.as_deref().unwrap_or_default().lines() {
            match bullet_bucket(line) {
                Some(Bucket::NewFeatures) => summary.new_features += 1,
                Some(Bucket::BugFixes) => summary.bug_fixes += 1,
                Some(Bucket::OtherUpdates) => summary.other_updates += 1,
                None => {}
            }
        }
    }
    Ok(summary)
}

pub trait ReleaseCheckFlows: Send + Sync + 'static {
    /// The latest release, `None` while the check is off, unconfigured or unavailable.
    fn latest_release(
        &self,
    ) -> impl Future<Output = Result<Option<LatestRelease>, AdminFailure>> + Send;
}

struct Cached {
    at: Instant,
    ttl: Duration,
    release: Option<LatestRelease>,
}

/// The service. `sources` is `None` offline or when either URL is empty.
pub struct ReleaseCheck<S, D> {
    settings: S,
    sources: Option<ReleaseSources<D>>,
    cache: Mutex<Option<Cached>>,
}

impl<S: SettingsRepo, D: RemoteDocument> ReleaseCheck<S, D> {
    pub fn new(settings: S, sources: Option<ReleaseSources<D>>) -> ReleaseCheck<S, D> {
        ReleaseCheck {
            settings,
            sources,
            cache: Mutex::new(None),
        }
    }

    /// The switch, read on every request: never written or unreadable is off.
    async fn enabled(&self) -> Result<bool, AdminFailure> {
        let stored = self
            .settings
            .get(NAMESPACE, None, None)
            .await
            .map_err(|error| {
                tracing::error!(%error, "release_check_setting_read_failed");
                AdminFailure::Persistence
            })?;
        Ok(stored.is_some_and(|row| {
            serde_json::from_value::<ReleaseCheckSettings>(row.value)
                .inspect_err(|error| tracing::error!(%error, "release_check_setting_unreadable"))
                .is_ok_and(|setting| setting.enabled)
        }))
    }

    async fn fetched(sources: &ReleaseSources<D>) -> Result<LatestRelease, String> {
        let feed = sources.feed.fetch().await.map_err(|e| e.to_string())?;
        let xml =
            String::from_utf8(feed).map_err(|_| "the release feed is not UTF-8".to_owned())?;
        let (version, url) = latest_feed_entry(&xml, &sources.feed_base)
            .ok_or_else(|| "the release feed lists no stable release".to_owned())?;
        let notes = sources.notes.fetch().await.map_err(|e| e.to_string())?;
        summarize(version, url, &notes).map_err(str::to_owned)
    }

    pub async fn latest_release(&self) -> Result<Option<LatestRelease>, AdminFailure> {
        if !self.enabled().await? {
            return Ok(None);
        }
        let Some(sources) = &self.sources else {
            return Ok(None);
        };
        // One entry, one lock: a miss fetches while the others wait, then they find the answer.
        let mut cache = self.cache.lock().await;
        if let Some(held) = cache.as_ref()
            && held.at.elapsed() < held.ttl
        {
            return Ok(held.release.clone());
        }
        let release = match Self::fetched(sources).await {
            Ok(release) => Some(release),
            Err(reason) => {
                tracing::warn!(%reason, "latest_release_unavailable");
                None
            }
        };
        *cache = Some(Cached {
            at: Instant::now(),
            ttl: if release.is_some() {
                RELEASE_TTL
            } else {
                UNAVAILABLE_TTL
            },
            release: release.clone(),
        });
        Ok(release)
    }
}

impl<S, D> ReleaseCheckFlows for ReleaseCheck<S, D>
where
    S: SettingsRepo + 'static,
    D: RemoteDocument + 'static,
{
    async fn latest_release(&self) -> Result<Option<LatestRelease>, AdminFailure> {
        ReleaseCheck::latest_release(self).await
    }
}
