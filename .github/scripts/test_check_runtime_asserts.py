import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

from check_runtime_asserts import changed_asserts, runtime_file


class RuntimeAssertTest(unittest.TestCase):
    def test_paths(self) -> None:
        self.assertTrue(runtime_file("litellm/proxy/auth/check.py"))
        for name in ("tests/a.py", "test/a.py", "test_a.py", "a_test.py", "conftest.py", "a.pyi"):
            self.assertFalse(runtime_file(f"litellm/{name}"), name)

    def test_only_changed_statements(self) -> None:
        source: Final = b"assert old\nvalue = 2\nif value: assert value > 0\n"
        self.assertEqual(changed_asserts(source, b"@@ -1,0 +2,2 @@"), [3])
        self.assertEqual(changed_asserts(source, b"@@ -2 +2 @@"), [])
        self.assertEqual(changed_asserts(source, b"@@ -2 +1,0 @@"), [])

    def test_comment_edit_requires_replacing_only_the_production_assert(self) -> None:
        checker: Final = Path(__file__).with_name("check_runtime_asserts.py").resolve()
        with TemporaryDirectory() as directory:
            root: Final = Path(directory)
            git: Final = ("git", "-C", directory, "-c", "user.name=CI", "-c", "user.email=ci@example.org")
            subprocess.run([*git, "init", "-q"], check=True)
            for comment in ("before", "after"):
                for path in ("litellm/example.py", "litellm/tests/example.py", "tests/test_example.py"):
                    file: Final = root / path
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_text(f"assert allowed  # {comment}\n", encoding="utf-8")
                subprocess.run([*git, "add", "."], check=True)
                subprocess.run([*git, "commit", "-qm", comment], check=True)

            result: Final = subprocess.run(
                [sys.executable, str(checker), "HEAD^"], cwd=root, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual([line.split(":", 1)[0] for line in result.stdout.splitlines()], ["litellm/example.py"])

    def test_multiline_condition(self) -> None:
        self.assertEqual(changed_asserts(b"assert (\n    value\n)\n", b"@@ -2 +2 @@"), [1])

    def test_line_removed_inside_multiline_condition(self) -> None:
        self.assertEqual(changed_asserts(b"assert (\n    value\n)\n", b"@@ -3 +2,0 @@"), [1])

    def test_comments_text_and_explicit_checks_are_allowed(self) -> None:
        source: Final = b"# assert value\nmessage = 'assert'\nif not value:\n    raise AssertionError(message)\n"
        self.assertEqual(changed_asserts(source, b"@@ -0,0 +1,4 @@"), [])


if __name__ == "__main__":
    unittest.main()
