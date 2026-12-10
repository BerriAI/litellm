from pathlib import Path

from litellm_proxy_extras.migration_numbers import newest_migration_number


def _build(
    tmp_path: Path, migrations: tuple[str, ...], manifest: str, deferred: tuple[str, ...] = ()
) -> tuple[Path, Path, Path]:
    migrations_dir = tmp_path / "migrations"
    deferred_dir = tmp_path / "deferred_migrations"
    for folder, names in ((migrations_dir, migrations), (deferred_dir, deferred)):
        for name in names:
            (folder / name).mkdir(parents=True)
            (folder / name / "migration.sql").write_text("SELECT 1;")
    manifest_path = tmp_path / "migration_numbers.txt"
    manifest_path.write_text(manifest)
    return migrations_dir, manifest_path, deferred_dir


def test_a_build_reports_the_highest_number_in_its_manifest(tmp_path: Path):
    migrations_dir, manifest, deferred_dir = _build(tmp_path, ("a", "b"), "1 a\n7 b\n")
    assert newest_migration_number(migrations_dir, manifest, deferred_dir) == 7


def test_a_build_shipping_a_migration_without_a_number_reports_none(tmp_path: Path):
    migrations_dir, manifest, deferred_dir = _build(tmp_path, ("a", "b", "forgotten"), "1 a\n2 b\n")
    assert newest_migration_number(migrations_dir, manifest, deferred_dir) is None


def test_a_build_that_only_adds_a_deferred_migration_reports_a_higher_number_than_the_one_before(tmp_path: Path):
    before = _build(tmp_path / "before", ("a",), "1 a\n")
    after = _build(tmp_path / "after", ("a",), "1 a\n2 drop_old\n", deferred=("drop_old",))
    assert newest_migration_number(*before) == 1
    assert newest_migration_number(*after) == 2


def test_a_build_shipping_a_deferred_migration_without_a_number_reports_none(tmp_path: Path):
    migrations_dir, manifest, deferred_dir = _build(tmp_path, ("a",), "1 a\n", deferred=("drop_old",))
    assert newest_migration_number(migrations_dir, manifest, deferred_dir) is None
