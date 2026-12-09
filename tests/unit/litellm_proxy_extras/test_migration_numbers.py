from pathlib import Path

from litellm_proxy_extras.migration_numbers import newest_migration_number


def _build(tmp_path: Path, migrations: tuple[str, ...], manifest: str) -> tuple[Path, Path]:
    migrations_dir = tmp_path / "migrations"
    for name in migrations:
        (migrations_dir / name).mkdir(parents=True)
        (migrations_dir / name / "migration.sql").write_text("SELECT 1;")
    manifest_path = tmp_path / "migration_numbers.txt"
    manifest_path.write_text(manifest)
    return migrations_dir, manifest_path


def test_a_build_reports_the_highest_number_in_its_manifest(tmp_path: Path):
    migrations_dir, manifest = _build(tmp_path, ("a", "b"), "1 a\n7 b\n")
    assert newest_migration_number(migrations_dir, manifest) == 7


def test_a_build_shipping_a_migration_without_a_number_reports_none(tmp_path: Path):
    migrations_dir, manifest = _build(tmp_path, ("a", "b", "forgotten"), "1 a\n2 b\n")
    assert newest_migration_number(migrations_dir, manifest) is None


def test_the_shipped_manifest_numbers_every_shipped_migration():
    assert newest_migration_number() is not None
