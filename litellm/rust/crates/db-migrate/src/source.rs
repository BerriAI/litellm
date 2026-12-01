//! Where the migrations a build ships come from. The engine reads every script through [`MigrationSource`], so any
//! source deploys the same way and records the same history.

use std::{collections::BTreeSet, fs, io, path::Path};

use crate::{Error, policy};

/// The migrations one build ships, by full name.
pub trait MigrationSource {
    /// Every migration's full name. The engine applies them in name order.
    fn names(&self) -> Result<BTreeSet<String>, Error>;

    /// The SQL of `name`, or `None` when this source has no such migration.
    fn read(&self, name: &str) -> Result<Option<Vec<u8>>, Error>;
}

/// Prisma's layout: one folder per migration, named by its full name and holding `migration.sql`.
#[derive(Clone, Copy, Debug)]
pub struct PrismaFolder<'a>(pub &'a Path);

const SCRIPT: &str = "migration.sql";

impl MigrationSource for PrismaFolder<'_> {
    fn names(&self) -> Result<BTreeSet<String>, Error> {
        let read = |source| Error::Read {
            path: self.0.to_owned(),
            source,
        };
        fs::read_dir(self.0)
            .map_err(read)?
            .filter_map(|entry| {
                entry
                    .and_then(|entry| Ok(entry.file_type()?.is_dir().then(|| entry.path())))
                    .transpose()
            })
            .map(|folder| {
                let folder = folder.map_err(read)?;
                if !folder.join(SCRIPT).is_file() {
                    return Err(Error::MissingScript { directory: folder });
                }
                folder
                    .file_name()
                    .and_then(|name| name.to_str())
                    .map(str::to_owned)
                    .ok_or_else(|| Error::InvalidName {
                        name: folder.display().to_string(),
                    })
            })
            .collect()
    }

    fn read(&self, name: &str) -> Result<Option<Vec<u8>>, Error> {
        if !is_folder_name(name) {
            return Ok(None);
        }
        let path = self.0.join(name).join(SCRIPT);
        match fs::read(&path) {
            Ok(source) => Ok(Some(source)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(Error::Read { path, source }),
        }
    }
}

/// A name that stays inside the folder: one path component, never `.` or `..`.
fn is_folder_name(name: &str) -> bool {
    Path::new(name).file_name().and_then(|n| n.to_str()) == Some(name) && !name.contains('\\')
}

/// One migration's SQL, with the checksum history records for it.
pub(crate) struct Script {
    pub name: String,
    pub checksum: String,
    pub sql: String,
}

pub(crate) fn source_of(source: &impl MigrationSource, name: &str) -> Result<Vec<u8>, Error> {
    source.read(name)?.ok_or_else(|| Error::UnknownMigration {
        name: name.to_owned(),
    })
}

pub(crate) fn script(source: &impl MigrationSource, name: &str) -> Result<Script, Error> {
    let bytes = source_of(source, name)?;
    let checksum = policy::checksum(&bytes);
    let sql = String::from_utf8(bytes).map_err(|_| Error::NotUtf8 {
        name: name.to_owned(),
    })?;
    Ok(Script {
        name: name.to_owned(),
        checksum,
        sql,
    })
}

/// Fails when a finished migration's SQL is no longer what history recorded for it.
pub(crate) fn verify(
    source: &impl MigrationSource,
    name: &str,
    recorded: &str,
) -> Result<(), Error> {
    let bytes = source_of(source, name)?;
    if policy::accepts_checksum(name, &bytes, recorded) {
        return Ok(());
    }
    Err(Error::UnrecognizedChecksum {
        name: name.to_owned(),
        recorded: recorded.to_owned(),
        actual: policy::checksum(&bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use tempfile::TempDir;

    fn folder(migrations: &[(&str, &[u8])]) -> TempDir {
        let directory = tempfile::tempdir().unwrap();
        for (name, sql) in migrations {
            fs::create_dir(directory.path().join(name)).unwrap();
            fs::write(directory.path().join(name).join(SCRIPT), sql).unwrap();
        }
        fs::write(
            directory.path().join("migration_lock.toml"),
            "provider = \"postgresql\"",
        )
        .unwrap();
        directory
    }

    #[rstest]
    fn lists_full_folder_names_and_skips_files() {
        let directory = folder(&[("020_b", b"SELECT 2;"), ("010_a", b"SELECT 1;")]);
        let names = PrismaFolder(directory.path()).names().unwrap();
        assert_eq!(names.into_iter().collect::<Vec<_>>(), ["010_a", "020_b"]);
    }

    #[rstest]
    fn a_folder_without_migration_sql_is_an_error() {
        let directory = folder(&[]);
        fs::create_dir(directory.path().join("010_empty")).unwrap();
        assert!(matches!(
            PrismaFolder(directory.path()).names(),
            Err(Error::MissingScript { directory: path }) if path.ends_with("010_empty")
        ));
    }

    #[rstest]
    #[case::parent("..")]
    #[case::nested("010_a/migration.sql")]
    #[case::backslash(r"a\b")]
    #[case::empty("")]
    #[case::absent("030_absent")]
    fn reads_nothing_outside_its_migrations(#[case] name: &str) {
        let directory = folder(&[("010_a", b"SELECT 1;")]);
        assert_eq!(PrismaFolder(directory.path()).read(name).unwrap(), None);
    }

    #[rstest]
    fn reports_a_script_it_cannot_read() {
        let directory = folder(&[]);
        fs::create_dir_all(directory.path().join("010_a").join(SCRIPT)).unwrap();
        assert!(matches!(
            PrismaFolder(directory.path()).read("010_a"),
            Err(Error::Read { path, .. }) if path.ends_with("010_a/migration.sql")
        ));
    }

    #[rstest]
    fn reads_the_script_with_the_checksum_of_its_bytes() {
        let directory = folder(&[("010_a", b"SELECT 1;\r\n")]);
        let script = script(&PrismaFolder(directory.path()), "010_a").unwrap();
        assert_eq!(script.sql, "SELECT 1;\r\n");
        assert_eq!(script.checksum, policy::checksum(b"SELECT 1;\r\n"));
    }

    #[rstest]
    fn refuses_sql_that_is_not_utf8() {
        let directory = folder(&[("010_a", b"SELECT '\xff';")]);
        assert!(matches!(
            script(&PrismaFolder(directory.path()), "010_a"),
            Err(Error::NotUtf8 { name }) if name == "010_a"
        ));
    }

    #[rstest]
    fn verify_rejects_changed_sql() {
        let directory = folder(&[("010_a", b"SELECT 1;\n")]);
        let source = PrismaFolder(directory.path());
        assert!(matches!(
            verify(&source, "010_a", &policy::checksum(b"SELECT 2;\n")),
            Err(Error::UnrecognizedChecksum { actual, .. }) if actual == policy::checksum(b"SELECT 1;\n")
        ));
        assert!(verify(&source, "010_a", &policy::checksum(b"SELECT 1;\n")).is_ok());
    }
}
