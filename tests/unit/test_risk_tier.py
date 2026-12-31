from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "ci" / "risk_tier.py"
CONFIG_PATH = REPO_ROOT / ".github" / "risk-tiers.yml"
DEVIN = "devin-ai-integration[bot]"
MODEL_MAP = "model_prices_and_context_window.json"


@pytest.fixture(scope="module")
def risk_tier():
    spec = importlib.util.spec_from_file_location("risk_tier", SCRIPT_PATH)
    assert spec and spec.loader, f"Could not load spec for {SCRIPT_PATH}"
    module = importlib.util.module_from_spec(spec)
    sys.modules["risk_tier"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("risk_tier", None)


@pytest.fixture(scope="module")
def rules(risk_tier):
    return risk_tier.Rules.from_config(risk_tier.load_config(CONFIG_PATH))


def _file_diff(path: str, added: Sequence[str] = (), deleted: Sequence[str] = ()) -> str:
    header = (
        f"diff --git a/{path} b/{path}\n"
        f"index 0000000..1111111 100644\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        f"@@ -1,{len(deleted)} +1,{len(added)} @@\n"
    )
    body = "".join(f"-{line}\n" for line in deleted) + "".join(f"+{line}\n" for line in added)
    return header + body


def _lines(count: int, prefix: str = "x = ") -> tuple[str, ...]:
    return tuple(f"{prefix}{index}" for index in range(count))


def _rename_diff(old: str, new: str, deleted: Sequence[str] = (), added: Sequence[str] = ()) -> str:
    header = f"diff --git a/{old} b/{new}\nsimilarity index 90%\nrename from {old}\nrename to {new}\n"
    if not deleted and not added:
        return header.replace("90%", "100%")
    hunk = f"index 0000000..1111111 100644\n--- a/{old}\n+++ b/{new}\n@@ -1,{len(deleted)} +1,{len(added)} @@\n"
    body = "".join(f"-{line}\n" for line in deleted) + "".join(f"+{line}\n" for line in added)
    return header + hunk + body


NEW_TEST = ("def test_regression():", "    assert True")


def _factor(verdict, name: str):
    return next(factor for factor in verdict.factors if factor.name == name)


def _verdict(risk_tier, rules, diff: str, author: str = DEVIN, from_fork: bool = False):
    return risk_tier.classify(risk_tier.parse_diff(diff), author, from_fork, rules)


def test_always_human_path_is_high_even_when_tiny_and_tested(risk_tier, rules):
    diff = _file_diff("litellm/proxy/auth/user_api_key_auth.py", added=("x = 1",)) + _file_diff(
        "tests/unit/proxy/auth/test_user_api_key_auth.py", added=NEW_TEST
    )
    verdict = _verdict(risk_tier, rules, diff)
    assert verdict.tier == "high"
    assert _factor(verdict, "paths").tier == "high"
    assert "litellm/proxy/auth/user_api_key_auth.py" in _factor(verdict, "paths").reason
    assert _factor(verdict, "size").tier == "low"
    assert _factor(verdict, "tests").tier == "low"


def test_docs_and_tests_only_change_is_low_on_every_factor(risk_tier, rules):
    diff = _file_diff("README.md", added=("hello",)) + _file_diff("tests/unit/test_docs.py", added=NEW_TEST)
    verdict = _verdict(risk_tier, rules, diff)
    assert verdict.tier == "low"
    assert {factor.tier for factor in verdict.factors} == {"low"}


def test_provider_change_with_regression_test_is_medium_by_path_only(risk_tier, rules):
    diff = _file_diff("litellm/llms/anthropic/chat/transformation.py", added=_lines(20)) + _file_diff(
        "tests/unit/llms/anthropic/test_chat_transformation.py", added=NEW_TEST
    )
    verdict = _verdict(risk_tier, rules, diff)
    assert verdict.tier == "medium"
    assert {factor.name: factor.tier for factor in verdict.factors} == {
        "paths": "medium",
        "modules": "low",
        "size": "low",
        "tests": "low",
        "author": "low",
    }


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (("litellm/llms/anthropic/chat/x.py",), "low"),
        (("litellm/llms/anthropic/chat/x.py", "litellm/types/llms/anthropic.py"), "medium"),
        (("litellm/llms/anthropic/chat/x.py", "litellm/llms/openai/chat/x.py", "litellm/types/llms/a.py"), "medium"),
        (
            (
                "litellm/llms/anthropic/chat/x.py",
                "litellm/llms/openai/chat/x.py",
                "litellm/types/llms/a.py",
                "litellm/ui/litellm-dashboard/src/a.tsx",
            ),
            "high",
        ),
    ],
)
def test_modules_factor_counts_distinct_production_modules(risk_tier, rules, paths, expected):
    diff = "".join(_file_diff(path, added=("x = 1",)) for path in paths)
    diff_with_tests = diff + _file_diff("tests/unit/test_a.py", added=NEW_TEST)
    assert _factor(_verdict(risk_tier, rules, diff_with_tests), "modules").tier == expected


def test_each_rust_crate_is_its_own_module(risk_tier, rules):
    diff = _file_diff("litellm/rust/crates/llms/src/openai.rs", added=("let x = 1;",)) + _file_diff(
        "litellm/rust/crates/gateway/src/main.rs", added=("let x = 1;",)
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "modules")
    assert factor.tier == "medium"
    assert factor.reason == "2 module(s): `litellm/rust/crates/gateway`, `litellm/rust/crates/llms`"


def test_sdk_plus_proxy_plus_router_is_high_on_modules_with_three_modules(risk_tier, rules):
    diff = "".join(
        _file_diff(path, added=("x = 1",))
        for path in (
            "litellm/main.py",
            "litellm/proxy/route_llm_request.py",
            "litellm/router_strategy/simple_shuffle.py",
        )
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "modules")
    assert factor.tier == "high"
    assert factor.reason.startswith("3 module(s) spanning sdk, proxy, router: ")


def test_proxy_plus_router_without_sdk_stays_medium_on_modules(risk_tier, rules):
    diff = _file_diff("litellm/proxy/route_llm_request.py", added=("x = 1",)) + _file_diff(
        "litellm/router_strategy/simple_shuffle.py", added=("x = 1",)
    )
    assert _factor(_verdict(risk_tier, rules, diff), "modules").tier == "medium"


def test_same_module_touched_twice_counts_once(risk_tier, rules):
    diff = _file_diff("litellm/llms/anthropic/chat/a.py", added=("x = 1",)) + _file_diff(
        "litellm/llms/anthropic/common_utils.py", added=("x = 1",)
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "modules")
    assert factor.tier == "low"
    assert factor.reason == "1 module(s): `litellm/llms/anthropic`"


@pytest.mark.parametrize(
    ("line_counts", "expected"),
    [
        ((33, 33, 33), "low"),
        ((34, 33, 33), "medium"),
        ((1, 1, 1, 1), "medium"),
        ((100, 100, 100, 99), "medium"),
        ((100, 100, 100, 100), "high"),
        ((1,) * 11, "high"),
    ],
)
def test_size_factor_thresholds(risk_tier, rules, line_counts, expected):
    diff = "".join(
        _file_diff(f"litellm/llms/provider{index}/chat/x.py", added=_lines(count))
        for index, count in enumerate(line_counts)
    )
    assert _factor(_verdict(risk_tier, rules, diff), "size").tier == expected


def test_generated_files_do_not_count_toward_size(risk_tier, rules):
    diff = _file_diff("litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts", added=_lines(5000)) + _file_diff(
        "litellm/llms/anthropic/chat/x.py", added=("x = 1",)
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "size")
    assert factor.tier == "low"
    assert factor.reason == "1 line(s) across 1 file(s) outside the docs, tests, and model map tiers"


def test_docs_and_tests_do_not_count_toward_size(risk_tier, rules):
    diff = (
        _file_diff("docs/my-website/docs/proxy/guide.md", added=_lines(5000, prefix="line "))
        + _file_diff("tests/unit/test_x.py", added=_lines(500) + NEW_TEST)
        + _file_diff("litellm/llms/anthropic/chat/x.py", added=("x = 1",))
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "size")
    assert factor.tier == "low"
    assert factor.reason == "1 line(s) across 1 file(s) outside the docs, tests, and model map tiers"


def test_pure_move_counts_no_lines_toward_size(risk_tier, rules):
    diff = _rename_diff("litellm/llms/anthropic/chat/old.py", "litellm/llms/anthropic/chat/new.py")
    factor = _factor(_verdict(risk_tier, rules, diff), "size")
    assert factor.tier == "low"
    assert factor.reason == "0 line(s) across 1 file(s) outside the docs, tests, and model map tiers"


def test_move_with_edits_counts_only_the_edited_lines(risk_tier, rules):
    diff = _rename_diff(
        "litellm/llms/anthropic/chat/old.py",
        "litellm/llms/anthropic/chat/new.py",
        deleted=_lines(2),
        added=_lines(2, prefix="y = "),
    )
    assert _factor(_verdict(risk_tier, rules, diff), "size").reason.startswith("4 line(s) across 1 file(s)")


def test_move_out_of_an_always_human_path_stays_high(risk_tier, rules):
    diff = _rename_diff("litellm/proxy/auth/old.py", "litellm/proxy/common_utils/old.py")
    factor = _factor(_verdict(risk_tier, rules, diff), "paths")
    assert factor.tier == "high"
    assert factor.reason == "always-human: `litellm/proxy/auth/old.py`"


def test_move_into_an_always_human_path_is_high(risk_tier, rules):
    diff = _rename_diff("litellm/proxy/utils/new.py", "litellm/proxy/auth/new.py")
    factor = _factor(_verdict(risk_tier, rules, diff), "paths")
    assert factor.tier == "high"
    assert factor.reason == "always-human: `litellm/proxy/auth/new.py`"


def test_removed_test_function_is_high(risk_tier, rules):
    diff = _file_diff("tests/unit/test_a.py", deleted=("def test_gone():", "    assert 1 == 1"))
    verdict = _verdict(risk_tier, rules, diff)
    assert verdict.tier == "high"
    assert _factor(verdict, "tests").reason == "1 test(s) removed: `test_gone`"


def test_swapping_one_test_for_another_still_counts_the_removed_one(risk_tier, rules):
    diff = _file_diff(
        "tests/unit/proxy/auth/test_keys.py",
        added=("def test_trivial():", "    assert True"),
        deleted=("def test_expired_key_is_rejected():", "    assert True"),
    )
    verdict = _verdict(risk_tier, rules, diff)
    assert verdict.tier == "high"
    assert _factor(verdict, "tests").reason == "1 test(s) removed: `test_expired_key_is_rejected`"


def test_renaming_a_typescript_test_counts_the_old_title_as_removed(risk_tier, rules):
    diff = _file_diff(
        "litellm/ui/litellm-dashboard/src/app/login/LoginPage.test.tsx",
        added=('it("shows the notice", () => {', "  expect(notice).toBeVisible();", "});"),
        deleted=('it("hides the notice", () => {', "  expect(notice).toBeVisible();", "});"),
    )
    assert _factor(_verdict(risk_tier, rules, diff), "tests").reason == "1 test(s) removed: `hides the notice`"


@pytest.mark.parametrize(
    ("added", "deleted", "reason"),
    [
        ((), ("#[test]", "fn rejects_expired_key() {", "}"), "1 test(s) removed"),
        ((), ("#[tokio::test]", "async fn rejects_expired_key() {", "}"), "1 test(s) removed"),
        (("#[ignore]",), (), "1 skip marker(s) added"),
        ((), ("    assert_eq!(status, 401);",), "1 assertion(s) removed"),
        ((), ("    assert_ne!(status, 200);",), "1 assertion(s) removed"),
    ],
)
def test_rust_tests_count_like_python_ones(risk_tier, rules, added, deleted, reason):
    diff = _file_diff("litellm/rust/crates/llms/tests/keys.rs", added=added, deleted=deleted)
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", reason)


@pytest.mark.parametrize(
    ("added", "deleted", "reason"),
    [
        (("__test__ = False",), (), "1 skip marker(s) added"),
        (("class KeyChecks:",), ("class TestKeyChecks:",), "1 test class(es) removed or renamed"),
    ],
)
def test_switching_off_pytest_collection_of_a_module_or_class_is_high(risk_tier, rules, added, deleted, reason):
    diff = _file_diff("tests/unit/proxy/auth/test_keys.py", added=added, deleted=deleted)
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", reason)


def test_deleting_a_go_test_counts_as_a_removed_test(risk_tier, rules):
    diff = _file_diff(
        "litellm/deploy/terraform/provider/litellm/resource_key_test.go",
        deleted=("func TestKeyRotates(t *testing.T) {", "}"),
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", "1 test(s) removed: `TestKeyRotates`")


def test_swapping_a_real_assertion_for_assert_true_is_high(risk_tier, rules):
    diff = _file_diff(
        "tests/unit/proxy/auth/test_keys.py",
        added=("    assert True",),
        deleted=("    assert response.status_code == 401",),
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", "1 assertion(s) removed")


def test_skipif_true_is_an_unconditional_skip(risk_tier, rules):
    diff = _file_diff("tests/unit/test_a.py", added=('@pytest.mark.skipif(True, reason="flaky")', *NEW_TEST))
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", "1 skip marker(s) added")


@pytest.mark.parametrize(
    ("added", "deleted", "expected"),
    [
        ((), ("    #[test]", "    fn rejects_expired_key() {}"), ("high", "1 test(s) removed")),
        (("    #[ignore]",), (), ("high", "1 skip marker(s) added")),
        (("    #[test]", "    fn rejects_expired_key() {}"), (), ("low", "1 test(s) added")),
    ],
)
def test_inline_rust_tests_in_src_count(risk_tier, rules, added, deleted, expected):
    diff = _file_diff("litellm/rust/crates/llms/src/openai.rs", added=added, deleted=deleted)
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == expected


@pytest.mark.parametrize(
    "replacement",
    ["    assert True", '    assert True, "covered elsewhere"', "    assert 1  # placeholder"],
)
def test_hollowing_an_assertion_out_is_high_with_or_without_a_message(risk_tier, rules, replacement):
    diff = _file_diff("tests/unit/test_a.py", added=(replacement,), deleted=("    assert out == expected",))
    assert _factor(_verdict(risk_tier, rules, diff), "tests").reason == "1 assertion(s) removed"


def test_a_conditional_skip_added_to_an_existing_test_is_a_silenced_test(risk_tier, rules):
    diff = _file_diff(
        "tests/unit/test_a.py", added=('@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs a key")',)
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", "1 skip call(s) added to existing tests")


def test_removing_an_assert_eq_from_an_inline_rust_test_is_high(risk_tier, rules):
    diff = _file_diff("litellm/rust/crates/llms/src/openai.rs", deleted=("        assert_eq!(status, 401);",))
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", "1 assertion(s) removed")


@pytest.mark.parametrize(
    ("added", "deleted"),
    [
        ((), ("    mock_client.assert_called_once_with(model='gpt-x')",)),
        (("    call()",), ("    with pytest.raises(ValueError):", "        call()")),
        (("    assert 1 == 1",), ("    assert result.status == 200",)),
        (("        self.assertTrue(True)",), ("        self.assertEqual(result.status, 200)",)),
        (("  expect(true).toBe(true);",), ("  expect(screen.queryByText(notice)).toBeNull();",)),
    ],
)
def test_hollowed_or_removed_assertions_of_any_style_are_high(risk_tier, rules, added, deleted):
    path = "litellm/ui/litellm-dashboard/src/a.test.tsx" if "expect" in "".join(deleted) else "tests/unit/test_a.py"
    factor = _factor(_verdict(risk_tier, rules, _file_diff(path, added=added, deleted=deleted)), "tests")
    assert factor.tier == "high"


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("tests/unit/test_a.py", 'pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="posix")'),
        ("litellm/ui/litellm-dashboard/e2e/login.spec.ts", "  test.skip(!process.env.UI_BASE_URL);"),
    ],
)
def test_a_conditional_skip_on_existing_tests_is_silencing(risk_tier, rules, path, line):
    factor = _factor(_verdict(risk_tier, rules, _file_diff(path, added=(line,))), "tests")
    assert (factor.tier, factor.reason) == ("high", "1 skip call(s) added to existing tests")


def test_removed_unittest_assertion_is_high(risk_tier, rules):
    diff = _file_diff("tests/unit/test_a.py", deleted=("        self.assertEqual(result.status, 200)",))
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert (factor.tier, factor.reason) == ("high", "1 assertion(s) removed")


@pytest.mark.parametrize(
    "marker",
    [
        '@pytest.mark.skip(reason="flaky")',
        "@pytest.mark.skip",
        'pytestmark = pytest.mark.skip("whole module is flaky")',
        '@pytest.mark.xfail(reason="broken since the refactor")',
        '@unittest.skip("flaky")',
    ],
)
def test_unconditional_skip_marker_is_high(risk_tier, rules, marker):
    diff = _file_diff("tests/unit/test_a.py", added=(marker, *NEW_TEST))
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "high"
    assert factor.reason == "1 skip marker(s) added"


@pytest.mark.parametrize(
    "guard",
    [
        '@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs a real key")',
        '    if not os.getenv("OPENAI_API_KEY"):',
        '        pytest.skip("needs a real key")',
        '@unittest.skipIf(sys.platform == "win32", "posix only")',
        '@unittest.skipUnless(HAS_REDIS, "needs redis")',
        'redis = pytest.importorskip("redis")',
    ],
)
def test_conditional_skip_is_not_a_silenced_test(risk_tier, rules, guard):
    diff = _file_diff("tests/unit/test_a.py", added=(guard, *NEW_TEST)) + _file_diff(
        "litellm/llms/anthropic/chat/x.py", added=("x = 1",)
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "low"
    assert factor.reason == "1 test(s) added"


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("tests/unit/test_a.py", '    pytest.skip("flaky since the refactor, see LIT-0000")'),
        ("tests/unit/test_a.py", 'redis = pytest.importorskip("redis")'),
        (
            "litellm/ui/litellm-dashboard/src/app/login/LoginPage.test.tsx",
            "  test.fixme(true, 'broken after the redesign');",
        ),
    ],
)
def test_skip_call_added_to_an_existing_test_is_high_even_without_production_code(risk_tier, rules, path, line):
    verdict = _verdict(risk_tier, rules, _file_diff(path, added=(line,)))
    assert verdict.tier == "high"
    assert _factor(verdict, "tests").reason == "1 skip call(s) added to existing tests"


def test_removing_a_skip_call_is_not_silencing(risk_tier, rules):
    diff = _file_diff("tests/unit/test_a.py", deleted=('    pytest.skip("flaky")',)) + _file_diff(
        "litellm/llms/anthropic/chat/x.py", added=("x = 1",)
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "medium"
    assert factor.reason == "tests edited, none added"


def test_weakened_assertions_are_high(risk_tier, rules):
    diff = _file_diff(
        "tests/unit/test_a.py",
        added=("    assert result",),
        deleted=("    assert result.status == 200", "    assert result.body == expected"),
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "high"
    assert factor.reason == "1 assertion(s) removed"


def test_renamed_test_file_is_not_a_deletion(risk_tier, rules):
    body = ("def test_kept():", "    assert kept()")
    diff = (
        _file_diff("tests/unit/test_old.py", deleted=body)
        + _file_diff("tests/unit/test_new.py", added=body)
        + _file_diff("litellm/llms/anthropic/chat/x.py", added=("x = 1",))
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "medium"
    assert factor.reason == "tests edited, none added"


@pytest.mark.parametrize(
    ("new_path", "deleted"),
    [
        ("litellm/llms/anthropic/chat/old_checks.py", ("def test_kept():", "    assert kept()")),
        ("litellm/llms/anthropic/chat/old_checks.py", ()),
    ],
)
def test_test_file_moved_out_of_the_test_paths_is_high(risk_tier, rules, new_path, deleted):
    diff = _rename_diff("tests/unit/test_old.py", new_path, deleted=deleted)
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "high"
    assert factor.reason == "1 test file(s) moved out of the test paths: `tests/unit/test_old.py`"


def test_test_file_renamed_inside_the_test_paths_is_not_moved_out(risk_tier, rules):
    diff = _rename_diff("tests/unit/test_old.py", "tests/unit/test_new.py") + _file_diff(
        "litellm/llms/anthropic/chat/x.py", added=("x = 1",)
    )
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "medium"
    assert factor.reason == "tests edited, none added"


def test_production_change_without_any_test_is_medium(risk_tier, rules):
    diff = _file_diff("litellm/llms/anthropic/chat/x.py", added=("x = 1",))
    factor = _factor(_verdict(risk_tier, rules, diff), "tests")
    assert factor.tier == "medium"
    assert factor.reason == "production code changed with no test touched"


@pytest.mark.parametrize(
    ("added", "expected"),
    [
        (('it("hides the notice", () => {', "  expect(screen.queryByText(notice)).toBeNull();", "});"), "low"),
        (('it.skip("hides the notice", () => {', "});"), "high"),
        (("test.skip('hides the notice', async () => {", "});"), "high"),
        (('it.only("hides the notice", () => {', "});"), "high"),
        (('describe.only("login", () => {', "});"), "high"),
        (('xit("hides the notice", () => {', "});"), "high"),
        (
            (
                'test("hides the notice", async ({ page }) => {',
                "  test.skip(!process.env.UI_BASE_URL, 'needs a UI');",
                "});",
            ),
            "low",
        ),
        (
            ('test("hides the notice", async ({ page }) => {', "  if (!process.env.UI_BASE_URL) test.skip();", "});"),
            "low",
        ),
    ],
)
def test_typescript_tests_count_like_python_ones(risk_tier, rules, added, expected):
    diff = _file_diff("litellm/ui/litellm-dashboard/src/app/login/LoginPage.test.tsx", added=added) + _file_diff(
        "litellm/ui/litellm-dashboard/src/app/login/LoginPage.tsx", added=("const x = 1;",)
    )
    assert _factor(_verdict(risk_tier, rules, diff), "tests").tier == expected


@pytest.mark.parametrize(
    ("author", "from_fork", "expected"),
    [
        (DEVIN, False, "low"),
        ("mateo-berri", False, "medium"),
        (DEVIN, True, "high"),
        ("jairandresdiazp", True, "high"),
    ],
)
def test_author_factor_on_a_production_change(risk_tier, rules, author, from_fork, expected):
    diff = _file_diff("litellm/llms/anthropic/chat/x.py", added=("x = 1",)) + _file_diff(
        "tests/unit/llms/anthropic/test_x.py", added=NEW_TEST
    )
    assert _factor(_verdict(risk_tier, rules, diff, author=author, from_fork=from_fork), "author").tier == expected


@pytest.mark.parametrize(
    ("author", "from_fork", "expected"),
    [
        (DEVIN, False, "low"),
        ("mateo-berri", False, "low"),
        (DEVIN, True, "high"),
        ("jairandresdiazp", True, "high"),
    ],
)
def test_docs_only_change_is_low_for_any_internal_author_and_high_from_a_fork(
    risk_tier, rules, author, from_fork, expected
):
    verdict = _verdict(risk_tier, rules, _file_diff("README.md", added=("hello",)), author=author, from_fork=from_fork)
    assert _factor(verdict, "author").tier == expected
    assert verdict.tier == expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("litellm/proxy/auth/user_api_key_auth.py", "high"),
        ("litellm/proxy/schema.prisma", "high"),
        ("litellm/proxy/common_utils/rbac_utils.py", "high"),
        ("litellm/proxy/common_utils/reset_budget_job.py", "high"),
        ("litellm/proxy/common_utils/credential_hydration.py", "high"),
        ("litellm/integrations/custom_guardrail.py", "high"),
        ("litellm/accounting/worker.py", "high"),
        ("litellm/rust/crates/gateway/src/callbacks/budget_check.rs", "high"),
        ("litellm/rust/crates/gateway/src/callbacks/spend_log.rs", "high"),
        ("litellm/rust/crates/python-bridge/src/redis/store/auth_cache.rs", "high"),
        ("litellm/scripts/check_test_quality.py", "high"),
        ("litellm/scripts/ci_cd/cost_map_guard.py", "high"),
        ("litellm/proxy/proxy_cli.py", "high"),
        ("litellm/deploy/docker/docker-entrypoint.sh", "high"),
        (".greptile/config.json", "high"),
        ("litellm/proxy/common_utils/callback_utils.py", "medium"),
        ("litellm/integrations/custom_logger.py", "medium"),
        ("tests/unit/proxy/test_reset_budget_job.py", "low"),
        ("litellm/router.py", "high"),
        ("litellm/router_core.py", "high"),
        ("litellm/router_attempt.py", "high"),
        ("litellm/router_python_host.py", "high"),
        ("litellm/router_rust/src/lib.rs", "high"),
        ("litellm/router_strategy/least_busy.py", "medium"),
        ("litellm/proxy/utils.py", "high"),
        ("litellm/proxy/prisma_migration.py", "high"),
        ("litellm/proxy/management/team.py", "high"),
        ("litellm/proxy/management_helpers/utils.py", "high"),
        ("litellm/proxy/common_utils/encrypt_decrypt_utils.py", "high"),
        ("litellm/proxy/common_utils/http_parsing_utils.py", "medium"),
        ("litellm/rust/crates/at-rest/src/lib.rs", "high"),
        ("litellm/rust/crates/secret-value/src/lib.rs", "high"),
        ("litellm/rust/crates/callbacks-parallel-request-limiter/src/lib.rs", "high"),
        ("litellm/packaging/litellm-core/build_backend.py", "high"),
        ("litellm/rust/.agents/skills/review/SKILL.md", "medium"),
        ("litellm/rust/.agents/skills/review/references/checklist.md", "medium"),
        ("litellm/ui/litellm-dashboard/SKILL.md", "medium"),
        ("tests/unit/skills/test_skills_data/test-skill-litellm/SKILL.md", "low"),
        ("litellm/proxy/common_utils/codex_base_instructions.md", "medium"),
        ("litellm/proxy/control_plane/auth/jwt.py", "high"),
        ("litellm/proxy/agent_endpoints/auth/agent_permission_handler.py", "high"),
        ("litellm/rust/crates/gateway/src/host/auth/key.rs", "high"),
        ("litellm/rust/crates/gateway/src/middleware/authenticate.rs", "high"),
        ("litellm/rust/crates/gateway/src/middleware/cors.rs", "medium"),
        ("litellm/llms/base_llm/chat/transformation.py", "medium"),
        ("litellm/proxy-extras/litellm_proxy_extras/destructive_migrations/20270101000000_drop_x.sql", "high"),
        ("litellm/proxy-extras/litellm_proxy_extras/migration_lock.py", "high"),
        ("litellm/_lazy_imports.py", "high"),
        ("litellm/_lazy_imports_registry.py", "high"),
        ("litellm/redis/stores/auth_cache/handle.py", "high"),
        ("litellm/redis/stores/spend_counters/handle.py", "high"),
        ("litellm/redis/stores/router_usage/handle.py", "medium"),
        ("litellm/rust/crates/redis-store/src/auth_cache/mod.rs", "high"),
        ("litellm/rust/crates/python-bridge/src/db_repository/team.rs", "high"),
        ("litellm/rust/crates/python-bridge/src/secrets/local.rs", "high"),
        ("litellm/rust/crates/python-bridge/src/budget_counters.rs", "high"),
        ("litellm/rust/crates/python-bridge/src/routes/chat.rs", "medium"),
        ("litellm/deploy/terraform/provider/go.sum", "high"),
        ("litellm/ui/litellm-dashboard/.npmrc", "high"),
        ("tests/code_coverage_tests/prevent_key_leaks_in_exceptions.py", "high"),
        ("tests/documentation_tests/test_env_keys.py", "high"),
        ("litellm/proxy/pass_through_endpoints/architecture.md", "high"),
        ("litellm/llms/anthropic/messages/architecture.md", "low"),
        ("litellm/proxy_auth/credentials.py", "high"),
        ("litellm/repositories/budget_repository.py", "high"),
        ("litellm/proxy-extras/litellm_proxy_extras/migrations/20260901_x/migration.sql", "high"),
        ("litellm/proxy-extras/litellm_proxy_extras/schema.prisma", "high"),
        ("litellm/deploy/docker/Dockerfile", "high"),
        ("litellm/ui/litellm-dashboard/package.json", "high"),
        ("litellm/scripts/type_check_gate.py", "high"),
        ("litellm/scripts/ruff_strict_gate.py", "high"),
        (".github/risk-tiers.yml", "high"),
        ("Makefile", "high"),
        ("uv.lock", "high"),
        ("litellm/enterprise/pyproject.toml", "high"),
        ("litellm/packaging/litellm-proxy/pyproject.toml", "high"),
        ("litellm/rust/Cargo.lock", "high"),
        ("litellm/rust/crates/llms/Cargo.toml", "high"),
        ("litellm/rust/rust-toolchain.toml", "high"),
        ("litellm/rust/crates/auth-aws/src/lib.rs", "high"),
        ("litellm/rust/crates/gateway-auth-core/src/key.rs", "high"),
        ("litellm/rust/crates/callbacks-budgets/src/lib.rs", "high"),
        ("litellm/rust/crates/spend-log-row/src/stamps.rs", "high"),
        ("litellm/rust/crates/db-resolve/src/lib.rs", "high"),
        ("litellm/rust/crates/repositories/src/lib.rs", "high"),
        ("litellm/rust/crates/cache-redis/src/lib.rs", "high"),
        ("litellm/rust/crates/router-core/src/lib.rs", "high"),
        ("litellm/rust/crates/secrets-aws/src/lib.rs", "high"),
        ("litellm/rust/crates/llms/src/openai.rs", "medium"),
        ("litellm/rust/crates/gateway/src/main.rs", "medium"),
        ("litellm/proxy/mcp_server/auth/litellm_auth_handler.py", "high"),
        ("litellm/proxy/mcp_server/outbound_credentials/x.py", "high"),
        ("litellm/proxy/mcp_server/discoverable_endpoints.py", "high"),
        ("litellm/proxy/mcp_server/oauth2_token_cache.py", "high"),
        ("litellm/proxy/mcp_server/byok_oauth_endpoints.py", "high"),
        ("litellm/proxy/mcp_server/bridge_token_flow.py", "high"),
        ("litellm/proxy/mcp_server/proxy_api_credentials.py", "high"),
        ("litellm/proxy/mcp_server/faults/render_oauth.py", "high"),
        ("litellm/proxy/mcp_server/faults/classify.py", "medium"),
        ("litellm/proxy/mcp_server/server.py", "medium"),
        ("litellm/enterprise/enterprise_hooks/banned_keywords.py", "high"),
        ("litellm/enterprise/litellm_enterprise/proxy/hooks/x.py", "high"),
        ("litellm/enterprise/litellm_enterprise/proxy/auth/x.py", "high"),
        ("litellm/enterprise/litellm_enterprise/proxy/management_endpoints/x.py", "high"),
        ("litellm/proxy/pass_through_endpoints/x.py", "high"),
        ("litellm/llms/bedrock/passthrough/x.py", "medium"),
        ("litellm/ui/litellm-dashboard/src/components/networking.tsx", "medium"),
        ("litellm/types/proxy/x.py", "medium"),
        ("litellm/ui/litellm-dashboard/src/app/login/LoginPage.test.tsx", "low"),
        ("tests/e2e/x.py", "low"),
        ("litellm/proxy-extras/tests/test_x.py", "low"),
        ("litellm/deploy/helm/litellm/Chart.yaml", "medium"),
        ("litellm/deploy/helm/litellm/README.md", "medium"),
        ("litellm/deploy/helm/litellm/tests/x.yaml", "medium"),
        ("litellm/deploy/helm/litellm/templates/tests/test-connection.yaml", "medium"),
        ("litellm/deploy/docker/tests/nonroot.yaml", "medium"),
        ("litellm/deploy/docker/entrypoint.sh", "high"),
        ("litellm/deploy/docker/build_admin_ui.sh", "medium"),
        ("litellm/proxy/credential_endpoints/endpoints.py", "high"),
        ("litellm/llms/anthropic/guardrail_translation/handler.py", "high"),
        ("litellm/proxy/common_utils/user_api_key_cache.py", "high"),
        ("litellm/proxy/common_utils/cache_invalidation_pubsub.py", "high"),
        ("litellm/proxy/common_utils/key_rotation_manager.py", "high"),
        ("litellm/proxy/common_utils/fips_jwt.py", "high"),
        ("litellm/integrations/custom_sso_handler.py", "high"),
        ("litellm/proxy/vertex_ai_endpoints/langfuse_endpoints.py", "high"),
        ("litellm/llms/openai/processor.py", "medium"),
        ("litellm/ui/litellm-dashboard/src/components/guardrail_table.test.tsx", "low"),
        ("litellm/ui/litellm-dashboard/src/components/guardrail_table.tsx", "medium"),
        ("litellm/scripts/README.md", "high"),
        ("litellm/proxy/guardrails/README.md", "high"),
        ("litellm/llms/anthropic/guardrail_translation/README.md", "low"),
        ("litellm/deploy/helm/litellm/templates/poddisruptionbudget.yaml", "medium"),
        ("litellm/integrations/secret_detect.png", "medium"),
        ("litellm/rust/crates/llms/tests/auth_header.rs", "low"),
        ("tests/typing/pyrightconfig.json", "high"),
        ("tests/e2e/pytest.ini", "high"),
        ("tests/e2e/ui/tests/integrationCritical/expected.json", "high"),
        ("litellm/rust/.cargo/config.toml", "high"),
        ("litellm/rust/clippy.toml", "high"),
        ("litellm/rust/crates/python-bridge/build.rs", "high"),
        ("litellm/ui/litellm-dashboard/eslint.config.mjs", "high"),
        ("CLAUDE.md", "medium"),
        ("AGENTS.md", "medium"),
        ("litellm/proxy/mcp_server/AGENTS.md", "medium"),
        ("tests/conftest.py", "medium"),
        ("tests/unit/conftest.py", "medium"),
        ("tests/e2e/junit_properties.py", "low"),
        ("litellm/ui/litellm-dashboard/tests/x.spec.ts", "low"),
        ("litellm/rust/crates/llms/tests/x.rs", "low"),
        ("litellm/enterprise/litellm_enterprise/proxy/common_utils/x.py", "medium"),
        ("model_prices_and_context_window.json", "low"),
        ("litellm/model_prices_and_context_window_backup.json", "low"),
        ("litellm/proxy/README.md", "low"),
        ("litellm/redis/stores/cache_invalidation/__init__.py", "high"),
        ("litellm/rust/crates/redis-store/src/cache_invalidation/mod.rs", "high"),
        ("litellm/redis/stores/transaction_buffer/handle.py", "high"),
        ("litellm/rust/crates/python-bridge/src/redis/store/transaction_buffer.rs", "high"),
        ("litellm/rust/crates/gateway/src/callbacks/parallel_request_limiter.rs", "high"),
        ("litellm/rust/crates/python-bridge/src/redis/store/rate_limits.rs", "high"),
        ("litellm/router_utils/pre_call_checks/model_rate_limit_check.py", "high"),
        ("litellm/proxy/agent_endpoints/team_grant.py", "high"),
        ("litellm/proxy/mcp_server/role_write_rules.py", "high"),
        ("litellm/proxy/config_resolvers/sso.py", "high"),
        ("litellm/litellm_core_utils/app_crypto.py", "high"),
        ("litellm/proxy/control_plane/store/crypto.py", "high"),
        ("litellm/proxy/control_plane/fleet/router.py", "high"),
        ("litellm/proxy/control_plane/roles/router.py", "high"),
        ("litellm/proxy/control_plane/health/router.py", "medium"),
        ("litellm/runtime/gateway/launch.py", "high"),
        ("litellm/runtime/gateway/main.py", "high"),
        ("litellm/llms/custom_httpx/http_handler.py", "high"),
        ("litellm/llms/openai/common_utils.py", "high"),
        ("litellm/integrations/lasso.py", "medium"),
        ("litellm/deploy/terraform/provider/litellm/data_source_key_test.go", "medium"),
    ],
)
def test_path_tier_from_the_checked_in_config(rules, path, expected):
    assert rules.path_tier(path) == expected


def test_human_opened_tests_only_change_is_low_on_every_factor(risk_tier, rules):
    diff = _file_diff("tests/unit/llms/anthropic/test_x.py", added=NEW_TEST)
    verdict = _verdict(risk_tier, rules, diff, author="mateo-berri")
    assert verdict.tier == "low"
    assert {factor.tier for factor in verdict.factors} == {"low"}


def test_human_opened_model_map_rewrite_is_medium_on_the_author_factor_too(risk_tier, rules):
    base = json.dumps({"gpt-x": {"input_cost_per_token": 1e-6}})
    head = json.dumps({"gpt-x": {"input_cost_per_token": 3e-6}})
    contents = {("base", MODEL_MAP): base, ("head", MODEL_MAP): head}
    changes = risk_tier.with_guards(
        risk_tier.parse_diff(_file_diff(MODEL_MAP, added=("changed",))),
        rules,
        "base",
        "head",
        lambda rev, p: contents[(rev, p)],
    )
    assert _factor(risk_tier.classify(changes, "mateo-berri", False, rules), "author").tier == "medium"


def _guarded_verdict(risk_tier, rules, path: str, base: str | None, head: str | None):
    contents = {("base", path): base, ("head", path): head}
    diff = _file_diff(path, added=("changed",))
    changes = risk_tier.with_guards(
        risk_tier.parse_diff(diff), rules, "base", "head", lambda rev, p: contents[(rev, p)]
    )
    return risk_tier.classify(changes, DEVIN, False, rules)


def test_additive_model_map_rows_stay_low(risk_tier, rules):
    base = json.dumps({"gpt-x": {"input_cost_per_token": 1e-6}})
    head = json.dumps({"gpt-x": {"input_cost_per_token": 1e-6}, "gpt-y": {"input_cost_per_token": 2e-6}})
    verdict = _guarded_verdict(risk_tier, rules, MODEL_MAP, base, head)
    assert verdict.tier == "low"
    assert _factor(verdict, "paths").reason == "docs, tests, or model map only"


@pytest.mark.parametrize(
    "head",
    [
        {"gpt-x": {"input_cost_per_token": 3e-6}},
        {"gpt-x-renamed": {"input_cost_per_token": 1e-6}},
        {},
    ],
)
def test_changed_or_removed_model_map_rows_are_medium(risk_tier, rules, head):
    base = json.dumps({"gpt-x": {"input_cost_per_token": 1e-6}})
    verdict = _guarded_verdict(risk_tier, rules, MODEL_MAP, base, json.dumps(head))
    assert verdict.tier == "medium"
    assert _factor(verdict, "paths").tier == "medium"
    assert _factor(verdict, "paths").reason == f"1 existing row(s) changed or removed in `{MODEL_MAP}`"


def test_a_new_provider_prefixed_row_over_an_existing_row_is_medium(risk_tier, rules):
    base = json.dumps({"gpt-x": {"input_cost_per_token": 1e-6}})
    head = json.dumps({"gpt-x": {"input_cost_per_token": 1e-6}, "openai/gpt-x": {"input_cost_per_token": 9e-6}})
    verdict = _guarded_verdict(risk_tier, rules, MODEL_MAP, base, head)
    assert verdict.tier == "medium"
    assert _factor(verdict, "paths").reason == (
        f"1 new row(s) change the price a name that already resolves gets in `{MODEL_MAP}`"
    )


@pytest.mark.parametrize(
    ("base", "head"),
    [
        (
            {"bedrock/meta.llama3-70b": {"input_cost_per_token": 2.65e-6}},
            {
                "bedrock/meta.llama3-70b": {"input_cost_per_token": 2.65e-6},
                "bedrock/eu-west-1/meta.llama3-70b": {"input_cost_per_token": 2.86e-6},
            },
        ),
        (
            {"gpt-4o-mini": {"input_cost_per_token": 1.5e-7}},
            {"gpt-4o-mini": {"input_cost_per_token": 1.5e-7}, "gpt-4o-mini-2024-07-18": {"input_cost_per_token": 3e-7}},
        ),
        (
            {"amazon.nova-2-lite-v1:0": {"input_cost_per_token": 3e-7}},
            {
                "amazon.nova-2-lite-v1:0": {"input_cost_per_token": 3e-7},
                "apac.amazon.nova-2-lite-v1:0": {"input_cost_per_token": 3.96e-7},
            },
        ),
        (
            {"anthropic.claude-x-v1:0": {"input_cost_per_token": 3e-6}},
            {
                "anthropic.claude-x-v1:0": {"input_cost_per_token": 3e-6},
                "bedrock/us-gov.anthropic.claude-x-v1:0": {"input_cost_per_token": 3.6e-6},
            },
        ),
    ],
)
def test_a_new_region_or_dated_row_priced_apart_from_the_name_it_shadows_is_medium(risk_tier, rules, base, head):
    verdict = _guarded_verdict(risk_tier, rules, MODEL_MAP, json.dumps(base), json.dumps(head))
    assert verdict.tier == "medium"


def test_a_new_bedrock_model_row_does_not_shadow_the_bare_model_name(risk_tier, rules):
    base = json.dumps({"nova-2-lite-v1:0": {"input_cost_per_token": 1e-7}})
    head = json.dumps(
        {"nova-2-lite-v1:0": {"input_cost_per_token": 1e-7}, "amazon.nova-2-lite-v1:0": {"input_cost_per_token": 3e-7}}
    )
    assert _guarded_verdict(risk_tier, rules, MODEL_MAP, base, head).tier == "low"


def test_a_new_prefixed_row_priced_like_the_row_it_shadows_stays_low(risk_tier, rules):
    base = json.dumps({"gpt-live-1.2": {"input_cost_per_second": 8.3e-4, "mode": "realtime"}})
    head = json.dumps(
        {
            "gpt-live-1.2": {"input_cost_per_second": 8.3e-4, "mode": "realtime"},
            "azure/gpt-live-1.2": {"input_cost_per_second": 8.3e-4, "mode": "realtime", "litellm_provider": "azure"},
        }
    )
    assert _guarded_verdict(risk_tier, rules, MODEL_MAP, base, head).tier == "low"


def test_new_model_map_file_is_low_and_unreadable_json_is_medium(risk_tier, rules):
    assert _guarded_verdict(risk_tier, rules, MODEL_MAP, None, "{}").tier == "low"
    assert _factor(_guarded_verdict(risk_tier, rules, MODEL_MAP, "{}", "not json"), "paths").tier == "medium"
    assert _factor(_guarded_verdict(risk_tier, rules, MODEL_MAP, "{}", None), "paths").tier == "medium"


def test_a_control_character_in_a_path_cannot_add_a_line_to_the_summary(risk_tier, rules):
    forged = "litellm/proxy/auth/x\nRISK_SUMMARY\ntier=low.py"
    verdict = risk_tier.classify(
        (risk_tier.FileChange(path=forged, added_lines=("x = 1",), deleted_lines=()),), DEVIN, False, rules
    )
    summary = verdict.summary_markdown()
    assert verdict.tier == "high"
    assert not any(line.startswith(("tier=", "RISK_SUMMARY")) for line in summary.splitlines())
    assert "`litellm/proxy/auth/x\\x0aRISK_SUMMARY\\x0atier=low.py`" in summary


def test_single_star_does_not_cross_directories(risk_tier):
    assert risk_tier.glob_to_regex("Dockerfile*").fullmatch("Dockerfile.database")
    assert risk_tier.glob_to_regex("Dockerfile*").fullmatch("docker/Dockerfile.database") is None
    assert risk_tier.glob_to_regex("scripts/*gate*").fullmatch("scripts/nested/type_check_gate.py") is None
    assert risk_tier.glob_to_regex("**/migrations/**").fullmatch("migrations/x.sql")


def test_parse_diff_handles_binary_deleted_and_dash_prefixed_lines(risk_tier):
    diff = (
        "diff --git a/img.png b/img.png\n"
        "index 0000000..1111111 100644\n"
        "Binary files a/img.png and b/img.png differ\n"
        "diff --git a/gone.sql b/gone.sql\n"
        "deleted file mode 100644\n"
        "index 1111111..0000000\n"
        "--- a/gone.sql\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "--- a sql comment\n"
        "-SELECT 1;\n"
    )
    changes = risk_tier.parse_diff(diff)
    assert [change.path for change in changes] == ["img.png", "gone.sql"]
    assert changes[0].line_count == 0
    assert changes[1].deleted_lines == ("-- a sql comment", "SELECT 1;")
    assert changes[1].added_lines == ()


def test_parse_diff_of_an_empty_diff_is_empty(risk_tier):
    assert risk_tier.parse_diff("") == ()


def test_parse_diff_reads_a_rename_as_one_change_with_both_paths(risk_tier):
    diff = _rename_diff("litellm/a/very_long_old_name.py", "litellm/b/new.py", deleted=("x = 1",), added=("x = 2",))
    changes = risk_tier.parse_diff(diff)
    assert len(changes) == 1
    assert changes[0].path == "litellm/b/new.py"
    assert changes[0].previous_path == "litellm/a/very_long_old_name.py"
    assert changes[0].paths == ("litellm/a/very_long_old_name.py", "litellm/b/new.py")
    assert changes[0].line_count == 2


def test_parse_diff_unquotes_renamed_paths(risk_tier):
    diff = (
        'diff --git "a/docs/we\\"ird.md" b/docs/plain.md\n'
        "similarity index 100%\n"
        'rename from "docs/we\\"ird.md"\n'
        "rename to docs/plain.md\n"
    )
    changes = risk_tier.parse_diff(diff)
    assert changes[0].paths == ('docs/we"ird.md', "docs/plain.md")


def test_parse_diff_decodes_git_quoted_paths_instead_of_dropping_them(risk_tier):
    diff = (
        "diff --git a/docs/plain.md b/docs/plain.md\n"
        "--- a/docs/plain.md\n"
        "+++ b/docs/plain.md\n"
        "@@ -0,0 +1 @@\n"
        "+hello\n"
        'diff --git "a/litellm/proxy/auth/we\\"ird\\ttab\\\\slash\\001.py" "b/litellm/proxy/auth/we\\"ird\\ttab\\\\slash\\001.py"\n'
        "new file mode 100644\n"
        '--- "a/litellm/proxy/auth/we\\"ird\\ttab\\\\slash\\001.py"\n'
        '+++ "b/litellm/proxy/auth/we\\"ird\\ttab\\\\slash\\001.py"\n'
        "@@ -0,0 +1,2 @@\n"
        "+def f():\n"
        "+    return 1\n"
    )
    changes = risk_tier.parse_diff(diff)
    assert [change.path for change in changes] == ["docs/plain.md", 'litellm/proxy/auth/we"ird\ttab\\slash\x01.py']
    assert [change.line_count for change in changes] == [1, 2]


def test_config_rejects_unknown_keys(risk_tier, tmp_path):
    bad = tmp_path / "risk-tiers.yml"
    bad.write_text(CONFIG_PATH.read_text() + "\nprompt: judge.md\n")
    with pytest.raises(ValidationError, match="Extra inputs"):
        risk_tier.load_config(bad)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        env={
            "PATH": os.environ["PATH"],
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@x",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@x",
        },
    ).stdout.strip()


def test_main_end_to_end_against_a_git_repo(risk_tier, tmp_path, capsys):
    repo = tmp_path / "repo"
    (repo / "litellm" / "caching").mkdir(parents=True)
    _git(tmp_path, "init", "-q", "-b", "main", "repo")
    (repo / "litellm" / "caching" / "caching.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "litellm" / "caching" / "caching.py").write_text("x = 2\n")
    _git(repo, "commit", "-q", "-am", "head")
    head = _git(repo, "rev-parse", "HEAD")
    json_out = tmp_path / "risk.json"

    exit_code = risk_tier.main(
        [
            "--config",
            str(CONFIG_PATH),
            "--base",
            base,
            "--head",
            head,
            "--author",
            DEVIN,
            "--repo",
            str(repo),
            "--json-out",
            str(json_out),
        ]
    )

    assert exit_code == 0
    payload = json.loads(json_out.read_text())
    assert payload["tier"] == "high"
    assert {factor["name"]: factor["tier"] for factor in payload["factors"]} == {
        "paths": "high",
        "modules": "low",
        "size": "low",
        "tests": "medium",
        "author": "low",
    }
    printed = capsys.readouterr().out
    assert printed.startswith("risk: high (shadow mode, nothing is blocked)")
    assert payload["summary"] == printed


def test_main_reads_both_sides_of_the_model_map_from_git(risk_tier, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", "repo")
    model_map = repo / "model_prices_and_context_window.json"
    model_map.write_text(json.dumps({"gpt-x": {"input_cost_per_token": 1e-6}}, indent=1))
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    model_map.write_text(json.dumps({"gpt-x": {"input_cost_per_token": 2e-6}}, indent=1))
    _git(repo, "commit", "-q", "-am", "reprice")
    head = _git(repo, "rev-parse", "HEAD")
    json_out = tmp_path / "risk.json"

    exit_code = risk_tier.main(
        [
            "--config",
            str(CONFIG_PATH),
            "--base",
            base,
            "--head",
            head,
            "--author",
            DEVIN,
            "--repo",
            str(repo),
            "--json-out",
            str(json_out),
        ]
    )

    assert exit_code == 0
    payload = json.loads(json_out.read_text())
    assert payload["tier"] == "medium"
    paths = next(factor for factor in payload["factors"] if factor["name"] == "paths")
    assert paths["reason"] == "1 existing row(s) changed or removed in `model_prices_and_context_window.json`"


def test_git_quoted_filename_still_reaches_the_paths_factor(risk_tier, rules, tmp_path):
    repo = tmp_path / "repo"
    (repo / "litellm" / "proxy" / "auth").mkdir(parents=True)
    _git(tmp_path, "init", "-q", "-b", "main", "repo")
    (repo / "README.md").write_text("base\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    quoted_name = 'we"ird\ttab\\slash.py'
    (repo / "litellm" / "proxy" / "auth" / quoted_name).write_text("def f():\n    return 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "head")
    head = _git(repo, "rev-parse", "HEAD")

    changes = risk_tier.parse_diff(risk_tier.git_diff(repo, base, head))

    assert [change.path for change in changes] == [f"litellm/proxy/auth/{quoted_name}"]
    assert changes[0].added_lines == ("def f():", "    return 1")
    verdict = risk_tier.classify(changes, DEVIN, False, rules)
    assert _factor(verdict, "paths").tier == "high"


def test_git_pure_move_is_one_zero_line_change(risk_tier, rules, tmp_path):
    repo = tmp_path / "repo"
    (repo / "litellm" / "proxy" / "auth").mkdir(parents=True)
    _git(tmp_path, "init", "-q", "-b", "main", "repo")
    (repo / "litellm" / "proxy" / "auth" / "checks.py").write_text("".join(f"x{i} = {i}\n" for i in range(300)))
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "litellm" / "proxy" / "utils").mkdir()
    _git(repo, "mv", "litellm/proxy/auth/checks.py", "litellm/proxy/utils/checks.py")
    _git(repo, "commit", "-q", "-m", "move")
    head = _git(repo, "rev-parse", "HEAD")

    changes = risk_tier.parse_diff(risk_tier.git_diff(repo, base, head))

    assert [change.paths for change in changes] == [("litellm/proxy/auth/checks.py", "litellm/proxy/utils/checks.py")]
    assert changes[0].line_count == 0
    verdict = risk_tier.classify(changes, DEVIN, False, rules)
    assert _factor(verdict, "paths").tier == "high"
    assert _factor(verdict, "size").tier == "low"
