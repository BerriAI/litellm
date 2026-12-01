//! LiteLLM migration names and the rules for SQL files that changed after they shipped.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::LazyLock,
};

use serde::Deserialize;
use sha2::{Digest, Sha256};

/// The name `prisma migrate resolve` gave the schema snapshot of a database baselined by older releases.
const LEGACY_BASELINE: &str = "0_init";

/// A released attempt of this migration that never applied may be rolled back, since the shipped file replaced it.
const SUPERSEDED: (&str, &str) = (
    "20260226120000_add_spend_log_tool_index",
    "019ae3e4e71f35763d6d515e1d463d97e75b8c50e7637c842e4e16ce59009a4b",
);

/// Each line names a migration and the checksums its file had in released builds, tab separated.
static RELEASED: LazyLock<BTreeMap<&'static str, Vec<&'static str>>> = LazyLock::new(|| {
    include_str!("../data/released_migration_checksums.txt")
        .lines()
        .filter_map(|line| {
            let mut fields = line.split('\t');
            Some((fields.next()?, fields.collect()))
        })
        .collect()
});

static INDEXES: LazyLock<Vec<ReplayableIndex>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/replayable_indexes.json"))
        .expect("the packaged index definitions are valid JSON")
});

/// An index a concurrent build may leave invalid. The engine verifies its definition and rebuilds it.
#[derive(Clone, Copy, Debug, Deserialize)]
pub(crate) struct ReplayableIndex {
    migration: &'static str,
    checksum: &'static str,
    pub name: &'static str,
    pub table: &'static str,
    pub definition: &'static str,
    pub predicate: Option<&'static str>,
}

pub(crate) fn replayable_index(name: &str, checksum: &str) -> Option<ReplayableIndex> {
    INDEXES
        .iter()
        .find(|index| index.migration == name && index.checksum == checksum)
        .copied()
}

pub(crate) fn is_superseded(name: &str, checksum: &str) -> bool {
    (name, checksum) == SUPERSEDED
}

/// The SHA-256 Prisma records for a migration file.
pub(crate) fn checksum(source: &[u8]) -> String {
    hex::encode(Sha256::digest(source))
}

/// Whether history may record `recorded` for the migration `name` whose file is now `source`. A checkout may have
/// changed the file's line endings, and a few files changed after they shipped.
pub fn accepts_checksum(name: &str, source: &[u8], recorded: &str) -> bool {
    let variants = line_ending_variants(source);
    let current = |hash: &str| variants.iter().any(|variant| variant == hash);
    current(recorded)
        || RELEASED.get(name).is_some_and(|released| {
            released.contains(&recorded) && released.iter().any(|hash| current(hash))
        })
}

fn line_ending_variants(source: &[u8]) -> [String; 3] {
    let (lf, crlf) = source.split_inclusive(|&byte| byte == b'\n').fold(
        (Sha256::new(), Sha256::new()),
        |(lf, crlf), line| match line.strip_suffix(b"\n") {
            Some(body) => {
                let body = body.strip_suffix(b"\r").unwrap_or(body);
                (
                    lf.chain_update(body).chain_update(b"\n"),
                    crlf.chain_update(body).chain_update(b"\r\n"),
                )
            }
            None => (lf.chain_update(line), crlf.chain_update(line)),
        },
    );
    [
        checksum(source),
        hex::encode(lf.finalize()),
        hex::encode(crlf.finalize()),
    ]
}

/// Bundled migrations history has not finished, in the order the engine applies them.
pub fn pending_names(bundled: &[String], finished: &[String]) -> Vec<String> {
    let finished: BTreeSet<&String> = finished.iter().collect();
    bundled
        .iter()
        .filter(|name| !finished.contains(name))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .cloned()
        .collect()
}

/// Active history entries this build does not ship, other than the legacy baseline.
pub fn unrecognized_history(bundled: &[String], active: &[String]) -> Vec<String> {
    let bundled: BTreeSet<&String> = bundled.iter().collect();
    active
        .iter()
        .filter(|name| !bundled.contains(name) && *name != LEGACY_BASELINE)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .cloned()
        .collect()
}

/// Finished migrations timestamped after every migration this build ships, so a newer build ran here.
pub fn newer_than_build(bundled: &[String], finished: &[String]) -> Vec<String> {
    let latest = bundled.iter().filter_map(|name| timestamp(name)).max();
    finished
        .iter()
        .filter(|name| timestamp(name).is_some_and(|stamp| Some(stamp) > latest))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .cloned()
        .collect()
}

fn timestamp(name: &str) -> Option<&str> {
    let (prefix, _) = name.split_once('_')?;
    (prefix.len() == 14 && prefix.bytes().all(|byte| byte.is_ascii_digit())).then_some(prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use std::{fs, path::Path};

    const MIGRATIONS: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../proxy-extras/litellm_proxy_extras/migrations"
    );

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn shipped(name: &str) -> Vec<u8> {
        fs::read(Path::new(MIGRATIONS).join(name).join("migration.sql")).unwrap()
    }

    #[rstest]
    #[case::same_file(b"SELECT 1;\n", true)]
    #[case::crlf_checkout(b"SELECT 1;\r\n", true)]
    #[case::changed_sql(b"SELECT 2;\n", false)]
    fn accepts_only_the_same_sql(#[case] source: &[u8], #[case] accepted: bool) {
        assert_eq!(
            accepts_checksum("custom", source, &checksum(b"SELECT 1;\n")),
            accepted
        );
    }

    #[rstest]
    fn accepts_a_released_checksum_of_a_file_that_changed_after_it_shipped() {
        let (name, hashes) = RELEASED
            .iter()
            .find(|(name, hashes)| {
                !line_ending_variants(&shipped(name)).contains(&hashes[0].to_string())
            })
            .expect("a released migration whose file changed since");
        assert!(accepts_checksum(name, &shipped(name), hashes[0]));
        assert!(!accepts_checksum(name, b"SELECT 1;\n", hashes[0]));
    }

    #[rstest]
    fn every_released_entry_still_matches_its_shipped_file() {
        for (name, hashes) in RELEASED.iter() {
            let variants = line_ending_variants(&shipped(name));
            assert!(
                hashes
                    .iter()
                    .any(|hash| variants.contains(&hash.to_string())),
                "{name} no longer matches any released checksum"
            );
        }
    }

    #[rstest]
    fn every_replayable_index_names_its_shipped_file() {
        for index in INDEXES.iter() {
            let source = shipped(index.migration);
            assert_eq!(
                checksum(&source),
                index.checksum,
                "{} changed",
                index.migration
            );
            assert!(
                String::from_utf8(source).unwrap().contains(index.name),
                "{} does not build {}",
                index.migration,
                index.name
            );
        }
    }

    #[rstest]
    #[case::listed(
        "20260415120000_health_check_latest_per_model_index",
        "e5dce697bc2b61744f058f64892ebd7ef4112a46fc82ba42cd6104785e977ccb",
        true
    )]
    #[case::other_checksum("20260415120000_health_check_latest_per_model_index", "00", false)]
    #[case::other_migration(
        "20250326162113_baseline",
        "e5dce697bc2b61744f058f64892ebd7ef4112a46fc82ba42cd6104785e977ccb",
        false
    )]
    fn finds_replayable_indexes_by_name_and_checksum(
        #[case] name: &str,
        #[case] checksum: &str,
        #[case] found: bool,
    ) {
        assert_eq!(replayable_index(name, checksum).is_some(), found);
    }

    #[rstest]
    #[case::backport(&["020_a", "020_b", "010_c"], &["020_a", "030_future"], &["010_c", "020_b"])]
    #[case::up_to_date(&["020_a"], &["020_a"], &[])]
    fn plans_each_unfinished_full_name_in_order(
        #[case] bundled: &[&str],
        #[case] finished: &[&str],
        #[case] expected: &[&str],
    ) {
        assert_eq!(
            pending_names(&names(bundled), &names(finished)),
            names(expected)
        );
    }

    #[rstest]
    #[case::unknown(&["020_a"], &["020_a", "030_b", "030_b"], &["030_b"])]
    #[case::legacy_baseline(&["020_a"], &["0_init", "020_a"], &[])]
    fn lists_history_this_build_does_not_ship(
        #[case] bundled: &[&str],
        #[case] active: &[&str],
        #[case] expected: &[&str],
    ) {
        assert_eq!(
            unrecognized_history(&names(bundled), &names(active)),
            names(expected)
        );
    }

    #[rstest]
    #[case::newer(&["20260101000000_a"], &["20260101000000_a", "20260201000000_b"], &["20260201000000_b"])]
    #[case::same_timestamp(&["20260101000000_a"], &["20260101000000_b"], &[])]
    #[case::older(&["20260101000000_a"], &["20251201000000_b"], &[])]
    #[case::short_prefix(&["20260101000000_a"], &["2027_b"], &[])]
    #[case::nothing_bundled(&[], &["20260101000000_a"], &["20260101000000_a"])]
    fn lists_history_from_a_newer_build(
        #[case] bundled: &[&str],
        #[case] finished: &[&str],
        #[case] expected: &[&str],
    ) {
        assert_eq!(
            newer_than_build(&names(bundled), &names(finished)),
            names(expected)
        );
    }

    #[rstest]
    #[case::superseded(SUPERSEDED.0, SUPERSEDED.1, true)]
    #[case::shipped(SUPERSEDED.0, "00", false)]
    fn recognizes_the_superseded_attempt(
        #[case] name: &str,
        #[case] checksum: &str,
        #[case] superseded: bool,
    ) {
        assert_eq!(is_superseded(name, checksum), superseded);
    }
}
