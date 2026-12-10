from pathlib import Path

from litellm_proxy_extras.destructive_migrations import shipped_destructive_migrations, split_statements


def test_statements_split_on_semicolons_that_end_a_statement():
    assert split_statements('DROP TABLE "a";\nALTER TABLE "b" DROP COLUMN "c";\n') == (
        'DROP TABLE "a";',
        'ALTER TABLE "b" DROP COLUMN "c";',
    )


def test_semicolons_inside_quotes_comments_and_do_bodies_do_not_split():
    do_block = "DO $$\nBEGIN\n    DELETE FROM a;\n    DELETE FROM b;\nEND\n$$;"
    sql = f"-- drop; later\n{do_block}\nUPDATE t SET v = 'a;b' /* c; d */ WHERE \"x;y\" = $tag$;$tag$;"
    assert split_statements(sql) == (
        f"-- drop; later\n{do_block}",
        "UPDATE t SET v = 'a;b' /* c; d */ WHERE \"x;y\" = $tag$;$tag$;",
    )


def test_a_file_with_only_comments_has_no_statements():
    assert split_statements("-- nothing here;\n/* or here; */\n") == ()


def test_destructive_migrations_are_read_in_name_order(tmp_path: Path):
    for name, sql in (("2_later", "DROP TABLE b;"), ("1_first", "DROP TABLE a; DROP TABLE c;")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "migration.sql").write_text(sql)
    assert shipped_destructive_migrations(tmp_path) == (
        ("1_first", ("DROP TABLE a;", "DROP TABLE c;")),
        ("2_later", ("DROP TABLE b;",)),
    )


def test_a_build_without_the_folder_ships_no_destructive_migrations(tmp_path: Path):
    assert shipped_destructive_migrations(tmp_path / "missing") == ()
