from pathlib import Path

from litellm_proxy_extras.newest_migration import newest_migration_name


def _build(tmp_path: Path, migrations: tuple[str, ...], destructive: tuple[str, ...] = ()) -> tuple[Path, Path]:
    migrations_dir = tmp_path / "migrations"
    destructive_dir = tmp_path / "destructive_migrations"
    for name in migrations:
        (migrations_dir / name).mkdir(parents=True)
        (migrations_dir / name / "migration.sql").write_text("SELECT 1;")
    for name in destructive:
        destructive_dir.mkdir(parents=True, exist_ok=True)
        (destructive_dir / f"{name}.sql").write_text("SELECT 1;")
    return migrations_dir, destructive_dir


def test_a_build_reports_the_migration_with_the_latest_date(tmp_path: Path):
    dirs = _build(tmp_path, ("20260301000000_b", "20260102000000_z", "20251231235959_c"))
    assert newest_migration_name(*dirs) == "20260301000000_b"


def test_a_date_only_folder_name_sorts_as_midnight_of_that_date(tmp_path: Path):
    dirs = _build(tmp_path / "earlier", ("20260108_short", "20260107235959_full"))
    assert newest_migration_name(*dirs) == "20260108_short"
    later = _build(tmp_path / "later", ("20260108_short", "20260108000001_full"))
    assert newest_migration_name(*later) == "20260108000001_full"


def test_folders_that_share_a_date_are_ordered_by_name(tmp_path: Path):
    dirs = _build(tmp_path, ("20260301000000_a", "20260301000000_b"))
    assert newest_migration_name(*dirs) == "20260301000000_b"


def test_a_build_that_only_adds_a_destructive_migration_reports_a_different_value(tmp_path: Path):
    before = _build(tmp_path / "before", ("20260301000000_add",))
    after = _build(tmp_path / "after", ("20260301000000_add",), destructive=("20260401000000_drop_old",))
    assert newest_migration_name(*before) == "20260301000000_add"
    assert newest_migration_name(*after) == "20260401000000_drop_old"


def test_a_build_with_no_migrations_reports_none(tmp_path: Path):
    assert newest_migration_name(tmp_path / "migrations", tmp_path / "destructive_migrations") is None
