"""Regression tests for tests/code_coverage_tests/check_example_pii.py."""

from __future__ import annotations

import base64
import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

SCRIPT_PATH: Final = Path(__file__).resolve().parent / "check_example_pii.py"
_SPEC: Final = importlib.util.spec_from_file_location("check_example_pii", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
checks: Final = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = checks
_SPEC.loader.exec_module(checks)

TEAM_EMAIL: Final = "jane" + "@" + "berri.ai"
ENCODED_TEAM_EMAIL: Final = "jane" + "%40" + "berri.ai"
PERSONAL_EMAIL: Final = "jane.doe" + "@" + "corp.internal"
LOOKALIKE_NOREPLY: Final = "user" + "@" + "evilnoreply.github.com"
REAL_PHONE: Final = "+1 099-" + "612-9992"
REAL_KEY: Final = "sk-" + "tXL0wt5lOOVK" + "9sfY2UacA"
REAL_JWT: Final = "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiJxN3Z6Mm1rOSJ9" + "." + "Zk9pW4xR8nB3hT6yU1oL5zC0dE9f"
DIGIT_FREE_KEY: Final = "sk-" + "tXLawtflOOVK" + "bsfYAUacA"
REDIS_URL: Final = "redis://" + "default" + ":" + "pass" + "word" + "@cache.internal.net:6379"
DATABASE_URL_LINE: Final = "DATABASE_URL=postgresql://admin:" + "password" + "@db.corp.io:5432/litellm"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _init_repo(root: Path) -> None:
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "test")
    _git(root, "config", "user.email", "test@example.com")


def _commit_all(root: Path, message: str = "base") -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", message, "--allow-empty")


def _write(root: Path, rel_path: str, content: str) -> None:
    target: Final = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_team_personal_and_percent_encoded_addresses_are_flagged() -> None:
    assert checks.example_pii_kinds(f'-d \'{{"user_email": "{TEAM_EMAIL}"}}\'') == ("email address",)
    assert checks.example_pii_kinds(f"contact {PERSONAL_EMAIL}") == ("email address",)
    assert checks.example_pii_kinds(
        f"curl -X GET 'http://localhost:4000/user/info?user_id={ENCODED_TEAM_EMAIL}'"
    ) == ("email address",)
    assert checks.example_pii_kinds(f"author {LOOKALIKE_NOREPLY}") == ("email address",)


@pytest.mark.parametrize(
    "line",
    [
        "alice@example.com",
        "bob@sub.example.org",
        "a@team.test",
        "x@host.invalid",
        "support@berri.ai",
        "http://localhost:4000/user/info?user_id=alice%40example.com",
        "git clone git@github.com:BerriAI/litellm.git",
        "1+someone@users.noreply.github.com",
        "postgresql://<user>:<password>@db.internal.svc:5432/litellm",
        REDIS_URL,
        DATABASE_URL_LINE,
        "owner support@litellm.ai",
        'DEFAULT_LITELLM_EMAIL = "notifications@alerts.litellm.ai"',
        '@router.post("/key/generate")',
        "<service-account>@<project>.iam.gserviceaccount.com",
    ],
)
def test_example_domains_public_inboxes_and_connection_strings_pass(line: str) -> None:
    assert checks.example_pii_kinds(line) == (), line


def test_addresses_in_url_path_or_query_are_flagged() -> None:
    assert checks.example_pii_kinds(f"https://dashboard.example.com/users/{TEAM_EMAIL}") == ("email address",)
    assert checks.example_pii_kinds(f"https://app.example.com/invite?email={PERSONAL_EMAIL}") == ("email address",)


def test_real_phone_numbers_are_flagged_and_555_numbers_pass() -> None:
    assert checks.example_pii_kinds(f"call {REAL_PHONE}") == ("phone number",)
    assert checks.example_pii_kinds("call +1 202-555-0123 or (202) 555-0199") == ()
    assert checks.example_pii_kinds("call 555-123-4567 or (555) 987-6543") == ()


def test_random_looking_keys_are_flagged_and_placeholders_pass() -> None:
    assert checks.example_pii_kinds(f'"key": "{REAL_KEY}"') == ("key",)
    assert checks.example_pii_kinds(f'"key": "{DIGIT_FREE_KEY}"') == ("key",)
    for suffix in (
        "your-key",
        "your-virtual-key-here",
        "test-example-key-123",
        "ExamplePlaceholderKey",
        "ant-api03-YOUR-KEY-HERE",
        "proj-XXXXXXXXXXXXXXXX1a",
    ):
        assert checks.example_pii_kinds("sk-" + suffix) == (), suffix


@pytest.mark.parametrize(
    "key",
    [
        "AIza" + "SyB7vQ2mK9pW4xR8nB3hT6yU1oL5zC0dE9f",
        "ghp_" + "Q7vZ2mK9pW4xR8nB3hT6yU1oL5zC0dE9fA2s",
        "sk_live_" + "Q7vZ2mK9pW4xR8nB3hT6yU1o",
        "AKIA" + "Q7VZ2MK9PW4XR8NB",
        "xoxb-" + "823594356941-2909677761890-" + "53eunRSObkkjM83a2648qGgi",
        "github_pat_" + "ZrVXDr0qT1vqHkN8ctjO77_MhYoFr8GSBzo6ovpCGSy3z8aWN4zRKnocdm3mUV4iPQOvyTnuMOzLbdWFsq",
        "rk_live_" + "rRb3P9BaTYC9UNwlTlQFPj2f",
        "hf_" + "Q7vZ2mK9pW4xR8nB3hT6yU1oL5zC0d",
        "gsk_" + "Q7vZ2mK9pW4xR8nB3hT6yU1oL5zC0dE9fA2sWq",
        "pplx-" + "Q7vZ2mK9pW4xR8nB3hT6yU1oL5zC0dE9fA2sWq",
        "r8_" + "Q7vZ2mK9pW4xR8nB3hT6yU1oL5zC0dE9f",
        "pypi-" + "AgEIcHlwaS5vcmc" + "CJGQ3ZjM5NzE0LWE2ZjYtNDRhZi1hMjE3",
        "SG." + "Q7vZ2mK9pW4xR8nB3hT6yU" + "." + "1oL5zC0dE9fA2sWqJ7vZ2mK9pW4xR8nB3hT6yU1oL5z",
        "xai-" + "Q7vZ2mK9pW4xR8nB3hT6yU1oL5zC0dE9fA2sWqJ7vZ2mK9pW4xR8nB3hT6yU1oL5zC0dE9fA2sWqJ7vZ2mK9",
        "glpat-" + "Q7vZ2mK9pW4xR8nB3hT6",
        "xapp-" + "1-A06K9PW4XR8-6947581293047-" + "e3b9a1f07c2d48b5a6e1f9d03c7b2a84f5e6d1c09b3a7f2e48d5c1b06a9e3f72",
    ],
    ids=[
        "google",
        "github",
        "stripe",
        "aws",
        "slack",
        "github_fine_grained",
        "stripe_restricted",
        "huggingface",
        "groq",
        "perplexity",
        "replicate",
        "pypi",
        "sendgrid",
        "xai",
        "gitlab",
        "slack_app",
    ],
)
def test_common_non_sk_key_formats_are_flagged(key: str) -> None:
    assert checks.example_pii_kinds(f'api_key="{key}"') == ("key",)


@pytest.mark.parametrize(
    "line",
    [
        "token = " + REAL_JWT,
        "Authorization: Bearer " + "Zk9pW4xR8nB3hT6yU1oL5zC0dE9fA2s",
        "Authorization: Basic " + base64.b64encode(b"admin:" + b"Zk9pW4xR8nB3").decode(),
        "postgresql://admin:" + "Zk9pW4xR8nB3" + "@db.corp.io:5432/litellm",
        "-----BEGIN PRIVATE KEY-----" + "\\n" + "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC",
        "url: https://hooks.slack.com/services/" + "T04Q7VZ2M" + "/B06K9PW4X" + "/fHOzP9UIfyzuNPxdOvYpEAlH",
        "redis://:" + "Zk9pW4xR8nB3" + "@cache.corp.io:6379",
        "postgresql://admin:" + "Zk9pW4xR8" + "@db.corp.io:5432/litellm",
        "postgresql://admin:" + "Zk9passW4xR8" + "@db.corp.io:5432/litellm",
        "postgresql://admin:" + "Zk9pW4xR" + "@db.corp.io:5432/litellm",
        "-----BEGIN PRIVATE KEY-----" + "\\n" + "M" + "IIBVAIBADANBgkq",
        "url: https://discord.com/api/webhooks/"
        + "1184729305618273940/"
        + "Zk9pW4xR8nB3hT6yU1oL5zC0dE9f-A2sWqJ7vQ2mK9pW4xR8nB3_hT6yU1oL5zC0dE9fA2sW",
        "Authorization: Basic " + base64.b64encode(b"admin:" + b"Zk9pW4xR8nB3" + b":ab").decode(),
        "Authorization: Basic " + base64.b64encode(b":" + b"Zk9pW4xR8nB3").decode(),
    ],
    ids=[
        "jwt",
        "bearer",
        "basic",
        "connection_string_password",
        "escaped_private_key",
        "slack_webhook",
        "redis_password_without_username",
        "nine_character_password",
        "password_containing_a_placeholder_word",
        "eight_character_password",
        "short_private_key_body",
        "discord_webhook",
        "basic_password_containing_a_colon",
        "basic_without_a_username",
    ],
)
def test_credential_shaped_values_are_flagged(line: str) -> None:
    assert checks.example_pii_kinds(line) == ("credential",)


def test_an_escaped_private_key_flags_only_its_own_line() -> None:
    key_line: Final = '"private_key": "-----BEGIN PRIVATE KEY-----' + "\\n" + "M" + 'IIEvQIBADANBgkqhkiG9w0BAQEFAASC",'
    assert checks.example_pii_kinds('"type": "service_account",', key_line) == ()
    assert checks.example_pii_kinds(key_line) == ("credential",)
    assert checks.example_pii_kinds(key_line, "", '"type": "service_account",') == ("credential",)


def test_a_private_key_block_split_across_lines_is_flagged() -> None:
    assert checks.example_pii_kinds("-----BEGIN RSA PRIVATE KEY-----", "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC") == (
        "credential",
    )
    assert checks.example_pii_kinds("-----BEGIN RSA PRIVATE KEY-----", "...") == ()


@pytest.mark.parametrize(
    "line",
    [
        "Authorization: Bearer <API_KEY>",
        "Authorization: Bearer $LITELLM_API_KEY",
        "Authorization: Bearer your-litellm-virtual-key-here",
        "Authorization: Basic " + base64.b64encode(b"admin:" + b"password").decode(),
        "postgresql://admin:" + "${DB_PASSWORD}" + "@db.corp.io:5432/litellm",
        "postgresql://admin:" + "<password>" + "@db.corp.io:5432/litellm",
        "-----BEGIN PRIVATE KEY-----" + "\\n" + "...",
        "Authorization: Bearer " + "abcdefghijklmnopqrstuvwxyz0123",
        "postgresql://u:" + "p" + "@h:5432/db",
        "postgresql://postgres:" + "postgres" + "@localhost:5432/litellm",
        "Authorization: Basic " + base64.b64encode(b"admin:" + b"admin").decode(),
        "Authorization: Bearer " + "os.environ/LITELLM_MASTER_KEY",
        "postgresql://u:" + "abc123" + "@h:5432/db",
        "postgresql://u:" + "MyPassword" + "@h:5432/db",
        "postgresql://u:" + "abcd1234" + "@h:5432/db",
        "api_key=" + "pypi-" + "AgEIcHlwaS5vcmc" + "your-pypi-token-goes-here-000000",
        "url: https://hooks.slack.com/services/" + "T00000000" + "/B00000000" + "/XXXXXXXXXXXXXXXXXXXXXXXX",
        "api_key=" + "SG." + "your_sendgrid_key_id00" + "." + "your_sendgrid_secret_goes_here_000000000000",
        "url: https://discord.com/api/webhooks/"
        + "000000000000000000/"
        + "your_discord_webhook_token_goes_here_000000000000000000000000000000000",
        "token="
        + "xapp-"
        + "1-A00000000-0000000000000-"
        + "0000000000000000000000000000000000000000000000000000000000000000",
        "token = " + "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" + "." + "xxxxxxxxxxxxxxxx",
        "-----BEGIN PRIVATE KEY-----" + "\\n" + "MIIxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        "redis://:" + "<password>" + "@cache.corp.io:6379",
        'api_key="' + "gsk_" + "yourGroqApiKeyHere123456" + '"',
        "token = " + "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" + "." + "signature",
        "postgresql://u:" + "Zk9pW4x" + "@h:5432/db",
    ],
    ids=[
        "bearer_angle",
        "bearer_env",
        "bearer_words",
        "basic_password",
        "env_password",
        "angle_password",
        "pem_dots",
        "bearer_sequential",
        "one_letter_password",
        "default_postgres_password",
        "basic_short_password",
        "bearer_os_environ",
        "short_password",
        "my_password",
        "sequential_password",
        "pypi_placeholder",
        "slack_webhook_placeholder",
        "sendgrid_placeholder",
        "discord_webhook_placeholder",
        "slack_app_placeholder",
        "jwt_placeholder_signature",
        "pem_placeholder_body",
        "redis_angle_password",
        "groq_placeholder",
        "jwt_word_signature",
        "seven_character_password",
    ],
)
def test_credential_placeholders_pass(line: str) -> None:
    assert checks.example_pii_kinds(line) == ()


@pytest.mark.parametrize(
    "line",
    [
        "- perplexity/" + "pplx-" + "embed-context-v1-0.6b",
        "path = self." + "hf_" + "model_cache_dir_v2 / name",
        'model = "' + "xai-" + 'grok-code-fast-1-preview"',
        "repo = " + "hf_" + "MetaLlama31Instruct8B" + "_weights",
        "name = " + "pplx-" + "MetaLlama31Instruct8B" + "-online",
    ],
    ids=[
        "perplexity_model_name",
        "hf_identifier",
        "xai_model_name",
        "hf_identifier_with_a_long_mixed_case_part",
        "pplx_name_with_a_long_mixed_case_part",
    ],
)
def test_names_that_start_with_a_vendor_key_prefix_pass(line: str) -> None:
    assert checks.example_pii_kinds(line) == ()


def test_a_bearer_jwt_is_reported_once() -> None:
    assert checks.example_pii_kinds("Authorization: Bearer " + REAL_JWT) == ("credential",)


def test_credential_findings_suggest_a_placeholder() -> None:
    assert "`<API_KEY>`" in checks.example_pii_message("credential", "litellm/proxy/auth/user_api_key_auth.py")


def test_a_bearer_key_with_a_known_prefix_is_reported_once_as_a_key() -> None:
    assert checks.example_pii_kinds("Authorization: Bearer " + "sk-" + "tXL0wt5lOOVK9sfY2UacAq7Zr3Np") == ("key",)
    assert checks.example_pii_kinds("Authorization: Bearer " + "sk-" + "your-litellm-key-goes-here") == ()


def test_slack_tokens_are_flagged_unless_their_secret_segment_is_a_placeholder() -> None:
    assert checks.example_pii_kinds("token: " + "xoxb-" + "698734563346-8406500001795-VxIhIJM0zP91zlBzgx1kpUtw") == ("key",)
    assert checks.example_pii_kinds("token: " + "xoxp-" + "900648952705-978578862751-490626953420-" + "e47e0720c0dc64f2bf76fd3e7e0262f1") == ("key",)
    assert checks.example_pii_kinds("token: " + "xoxb-" + "123456789012-1234567890123-" + "yourslacktokenhere000000") == ()
    assert checks.example_pii_kinds("token: " + "xoxb-" + "your-bot-" + "token-here") == ()
    assert checks.example_pii_kinds("token: " + "xoxb-" + "123456789012-1234567890123-" + "Qm7pABCDw2Rt9kZx3nLv8sHj") == ()


def test_aws_key_ids_are_flagged_without_the_sk_entropy_and_digit_rules() -> None:
    assert checks.example_pii_kinds("aws_access_key_id: " + "AKIA" + "HVQKRMPNHVQKRMWZ") == ("key",)
    assert checks.example_pii_kinds("aws_access_key_id: " + "ASIA" + "HVQKRMPNHVQKRMWZ") == ("key",)
    assert checks.example_pii_kinds("aws_access_key_id: " + "AKIA" + "YOURACCESSKEYID1") == ()


def test_documented_aws_example_key_and_region_constants_pass() -> None:
    assert checks.example_pii_kinds("AKIA" + "IOSFODNN7EXAMPLE") == ()
    assert checks.example_pii_kinds("ASIA_PACIFIC_SOUTHEAST_1 = 'ap-southeast-1'") == ()


@pytest.mark.parametrize(
    "key",
    [
        "sk-" + "6454dc3a3868d805" + "88acc2cbdb6dc906",
        "sk-or-v1-" + "1590fe1313dc2b7231bec048204f7350" + "72c012aaafa96766a123461496fb448e",
        "xoxp-" + "900648952705-978578862751-490626953420-" + "09d5a2aba1f411bf" + "dcbaf895c8945d7b",
        "sk-" + "408340e5b053" + "10e1c8049d42",
    ],
    ids=["hex_below_the_base64_entropy_floor", "long_hex_with_one_run", "slack_hex_secret_with_one_run", "short_hex"],
)
def test_random_hex_keys_are_flagged_despite_their_smaller_alphabet(key: str) -> None:
    assert checks.example_pii_kinds(f'api_key="{key}"') == ("key",)


def test_a_long_random_key_with_one_chance_run_is_flagged() -> None:
    key: Final = (
        "sk-"
        + "ant-api03-HCUjhVvX5FLFtK30JDqPGfbS6J"
        + "IF2JZvWX6qag4SEX2K8l0R5HfCvQddddrqUI"
        + "yuLfXCbNZH8rs29wKVNNDDHzoHKdHV5"
        + "key"
    )
    assert checks.example_pii_kinds(key) == ("key",)


@pytest.mark.parametrize(
    "suffix",
    ["0123456789abcdef0123456789abcdef", "deadbeefdeadbeefdeadbeefdeadbeef", "1234abcd5678ef901234abcd5678ef90"],
    ids=["sequential", "repeated_word", "two_runs"],
)
def test_patterned_hex_placeholders_pass(suffix: str) -> None:
    assert checks.example_pii_kinds("sk-" + suffix) == ()


@pytest.mark.parametrize(
    "value",
    [
        "AKIA" + "X" * 16,
        "AKIA" + "0" * 16,
        "ASIA" + "X" * 16,
        "sk-" + "fedcba9876543210" * 2,
        "sk-" + "zyxwvutsrqponmlkjihgfedcba",
        "sk-" + "q7w3e9r1t5" * 4,
        "sk-" + "83920174658302917465",
        "sk-" + "qwertyuiopasdfghjkl",
        "sk-" + "DeadBeefCafeF00d" + "DeadBeefFaceB00c",
        "xoxb-" + "123456789012-1234567890123-" + "YourSlackBotTokenGoesHere",
        "xoxb-" + "123456789012-1234567890123-" + "q7w3e9r1t5" * 2 + "q7w3",
        "sk-or-v1-" + ("3a7f19c5e" * 8)[:64],
    ],
    ids=[
        "aws_all_x",
        "aws_all_zero",
        "sts_all_x",
        "descending_hex",
        "descending_letters",
        "repeated_short_pattern",
        "digits_only",
        "single_case_letters",
        "mixed_case_hex_words",
        "slack_placeholder_words",
        "slack_repeated_pattern",
        "repeated_hex_pattern_after_a_dash",
    ],
)
def test_repeated_descending_and_word_placeholders_pass(value: str) -> None:
    assert checks.example_pii_kinds(f'api_key="{value}"') == ()


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (REAL_KEY, "key"),
        ("AKIA" + "Q7VZ2MK9PW4XR8NB", "key"),
        (REAL_PHONE, "phone number"),
        (TEAM_EMAIL, "email address"),
        (REAL_JWT, "credential"),
    ],
    ids=["sk_key", "aws_key_id", "phone", "email", "jwt"],
)
@pytest.mark.parametrize("escape", ["\\n", "\\r", "\\t", "\\u2014"], ids=["newline", "return", "tab", "unicode"])
def test_values_right_after_an_escape_in_the_snapshot_are_flagged(value: str, kind: str, escape: str) -> None:
    assert checks.example_pii_kinds('"description": "Example:' + escape + value + '"') == (kind,)


@pytest.mark.parametrize("escape", ["\\n", "\\r", "\\t", "\\u2014"], ids=["newline", "return", "tab", "unicode"])
def test_public_inbox_right_after_an_escape_in_the_snapshot_passes(escape: str) -> None:
    assert checks.example_pii_kinds('"description": "Contact:' + escape + "support" + "@" + "berri.ai" + '"') == ()


@pytest.mark.parametrize(
    "path", ["litellm/proxy/_lazy_openapi_snapshot.json", "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts"]
)
def test_findings_in_generated_files_point_to_the_source_they_come_from(path: str) -> None:
    assert "in the source this file is generated from" in checks.example_pii_message("key", path)
    assert "generated" not in checks.example_pii_message("key", "litellm/proxy/_types.py")


def test_keys_without_mixed_case_are_flagged_and_low_entropy_or_sequential_placeholders_pass() -> None:
    assert checks.example_pii_kinds("sk-" + "9f86d081884c7d65" + "9a2feaa0c55ad015") == ("key",)
    assert checks.example_pii_kinds("sk-" + "q8w3e9r2t7y4u1i6o5p0a9s8d7f6g5h4j3k2l1z0x9c8v7b6") == ("key",)
    assert checks.example_pii_kinds("sk-" + "abababab12121212") == ()
    assert checks.example_pii_kinds("sk-" + "1234tokenvaluexyzQ") == ()


@pytest.mark.parametrize("number", ["+1" + "0996129992", "(099)" + "612-9992", "1-099-" + "612-9992"])
def test_compact_parenthesized_and_leading_one_phone_numbers_are_flagged(number: str) -> None:
    assert checks.example_pii_kinds(f"call {number}") == ("phone number",)


@pytest.mark.parametrize("number", ["+1202555" + "0123", "+1555202" + "0123"])
def test_compact_numbers_with_a_555_area_or_exchange_pass(number: str) -> None:
    assert checks.example_pii_kinds(f"call {number}") == ()


@pytest.mark.parametrize("line", ["sizes 64 128-256-1024", "range 128-256-1024 2048", "id 099-612-9992-01"])
def test_dashed_digits_inside_a_longer_number_run_are_not_phone_numbers(line: str) -> None:
    assert checks.example_pii_kinds(line) == ()


@pytest.mark.parametrize("word", ["your", "example", "placeholder", "test"])
def test_one_placeholder_word_makes_an_otherwise_random_key_pass(word: str) -> None:
    random_part: Final = "Q7vZ2mK9" + "pW4xR8nB3"
    assert checks.example_pii_kinds("sk-" + random_part) == ("key",)
    assert checks.example_pii_kinds("sk-" + word + random_part) == ()


def test_a_keep_marker_comment_never_keeps_a_real_value(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _commit_all(tmp_path)
    _write(
        tmp_path,
        "litellm/proxy/vendor.py",
        f'owner: str = Field(description="Escalate to {TEAM_EMAIL}")  # keep-example-pii\n'
        f'def route():\n    """Key {REAL_KEY}"""  # keep-example-pii\n',
    )

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.line_no, f.kind) for f in findings] == [(1, "email address"), (3, "key")]


def test_only_added_lines_in_proxy_and_generated_types_are_reported(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/_types.py", f'OLD = "{TEAM_EMAIL}"\n')
    _write(tmp_path, "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts", f"/** Old {TEAM_EMAIL} */\n")
    _write(tmp_path, "litellm/proxy/_lazy_openapi_snapshot.json", '{"paths": {}}\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/_types.py", f'OLD = "{TEAM_EMAIL}"\nNEW = "{PERSONAL_EMAIL}"\n')
    _write(
        tmp_path,
        "litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts",
        f"/** Old {TEAM_EMAIL} */\n/** New {REAL_KEY} */\n",
    )
    _write(
        tmp_path,
        "litellm/proxy/_lazy_openapi_snapshot.json",
        f'{{"description": "Contact {TEAM_EMAIL}"}}\n',
    )
    _write(tmp_path, "litellm/proxy/_experimental/out/chunk.js", f'const x = "{PERSONAL_EMAIL}";\n')
    _write(tmp_path, "litellm/proxy/new_endpoint.py", f'"""Key {REAL_KEY}"""\n')

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    locations: Final = sorted((f.path, f.line_no, f.kind) for f in findings)
    assert locations == [
        ("litellm/proxy/_lazy_openapi_snapshot.json", 1, "email address"),
        ("litellm/proxy/_types.py", 2, "email address"),
        ("litellm/proxy/new_endpoint.py", 1, "key"),
        ("litellm/ui/litellm-dashboard/src/lib/http/schema.d.ts", 2, "key"),
    ]


def test_a_line_moved_to_another_file_passes_and_an_edited_one_is_flagged(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/old_module.py", f'import os\nOWNER = "{TEAM_EMAIL}"\nKEY = "{REAL_KEY}"\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/old_module.py", "import os\n")
    _write(
        tmp_path,
        "litellm/proxy/new_module.py",
        f'class Settings:\n    OWNER = "{TEAM_EMAIL}"\n    API_KEY = "{REAL_KEY}"\n',
    )
    _git(tmp_path, "add", "-A")

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no, f.kind) for f in findings] == [("litellm/proxy/new_module.py", 3, "key")]


def test_lines_moved_out_of_a_deleted_file_pass(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/old_module.py", f'KEY = "{REAL_KEY}"\n')
    _commit_all(tmp_path)

    (tmp_path / "litellm/proxy/old_module.py").unlink()
    _write(
        tmp_path,
        "litellm/proxy/new_module.py",
        f'import json\nimport logging\n\nlogger = logging.getLogger(__name__)\n\n\nclass Settings:\n    KEY = "{REAL_KEY}"\n',
    )
    _git(tmp_path, "add", "-A")

    assert checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path) == ()


def test_extra_copies_of_a_moved_line_are_flagged(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/old_module.py", f'import os\nKEY = "{REAL_KEY}"\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/old_module.py", "import os\n")
    _write(
        tmp_path,
        "litellm/proxy/new_module.py",
        f'import json\n\nKEY = "{REAL_KEY}"\nKEY = "{REAL_KEY}"\n',
    )
    _write(tmp_path, "litellm/proxy/other_module.py", f'KEY = "{REAL_KEY}"\n')
    _git(tmp_path, "add", "-A")

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert sorted((f.path, f.line_no, f.kind) for f in findings) == [
        ("litellm/proxy/new_module.py", 4, "key"),
        ("litellm/proxy/other_module.py", 1, "key"),
    ]


def test_a_private_key_block_added_across_two_lines_is_flagged(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/auth_docs.py", '"""Doc"""\n')
    _commit_all(tmp_path)

    _write(
        tmp_path,
        "litellm/proxy/auth_docs.py",
        '"""Doc\n' + "-----BEGIN PRIVATE KEY-----\n" + "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n" + '"""\n',
    )

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no, f.kind) for f in findings] == [("litellm/proxy/auth_docs.py", 2, "credential")]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("M" + "IIEvQIBADANBgkqhkiG9w0BAQEFAASC", [("litellm/proxy/auth_docs.py", 3, "credential")]),
        ("YourBase64EncodedPrivateKeyHere", []),
    ],
    ids=["real_body", "placeholder_body"],
)
def test_a_private_key_body_changed_under_an_unchanged_header_is_checked(
    tmp_path: Path, body: str, expected: list[tuple[str, int, str]]
) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/auth_docs.py", '"""Doc\n' + "-----BEGIN PRIVATE KEY-----\n" + '..."""\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/auth_docs.py", '"""Doc\n' + "-----BEGIN PRIVATE KEY-----\n" + body + '"""\n')

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no, f.kind) for f in findings] == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("M" + "IIEvQIBADANBgkqhkiG9w0BAQEFAASC", [("litellm/proxy/auth_docs.py", 2, "credential")]),
        ("YourBase64EncodedPrivateKeyHere", []),
    ],
    ids=["real_body", "placeholder_body"],
)
def test_a_private_key_header_added_above_an_unchanged_body_is_checked(
    tmp_path: Path, body: str, expected: list[tuple[str, int, str]]
) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/auth_docs.py", '"""Doc\n' + body + '\n"""\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/auth_docs.py", '"""Doc\n' + "-----BEGIN PRIVATE KEY-----\n" + body + '\n"""\n')

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no, f.kind) for f in findings] == expected


def test_a_private_key_header_added_above_a_moved_body_is_flagged(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    body: Final = "M" + "IIEvQIBADANBgkqhkiG9w0BAQEFAASC"
    _write(tmp_path, "litellm/proxy/old_docs.py", f'"""\n{body}\n"""\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/old_docs.py", "")
    _write(tmp_path, "litellm/proxy/auth_docs.py", '"""\n' + "-----BEGIN PRIVATE KEY-----\n" + body + '\n"""\n')
    _git(tmp_path, "add", "-A")

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no, f.kind) for f in findings] == [("litellm/proxy/auth_docs.py", 2, "credential")]


@pytest.mark.parametrize("added_above", [False, True], ids=["added_below", "added_above"])
def test_an_unchanged_private_key_line_does_not_flag_an_added_line_next_to_it(
    tmp_path: Path, added_above: bool
) -> None:
    _init_repo(tmp_path)
    key_line: Final = 'KEY = "-----BEGIN PRIVATE KEY-----' + "\\n" + "M" + 'IIEvQIBADANBgkqhkiG9w0BAQEFAASC"\n'
    added_line: Final = 'TYPE = "service_account"\n'
    _write(tmp_path, "litellm/proxy/auth_docs.py", key_line)
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/auth_docs.py", added_line + key_line if added_above else key_line + added_line)

    assert checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path) == ()


def test_a_copy_in_an_unchecked_file_does_not_use_up_a_moved_line_pass(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/old_module.py", f'import os\nOWNER = "{TEAM_EMAIL}"\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/old_module.py", "import os\n")
    _write(tmp_path, "litellm/proxy/README.md", f'OWNER = "{TEAM_EMAIL}"\n')
    _write(tmp_path, "litellm/proxy/new_module.py", f'OWNER = "{TEAM_EMAIL}"\n')
    _git(tmp_path, "add", "-A")

    assert checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path) == ()


def test_a_value_moved_from_an_unchecked_file_into_a_checked_one_is_flagged(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/example_config.yaml", f'api_key: "{REAL_KEY}"\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/example_config.yaml", "")
    _write(tmp_path, "litellm/proxy/cli.py", f'"""\napi_key: "{REAL_KEY}"\n"""\n')
    _git(tmp_path, "add", "-A")

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no, f.kind) for f in findings] == [("litellm/proxy/cli.py", 2, "key")]


def test_added_lines_starting_with_plus_signs_are_checked(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/endpoints.py", '"""Doc"""\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/endpoints.py", f'"""Doc\n++ {PERSONAL_EMAIL}\nNew {TEAM_EMAIL}\n"""\n')
    findings: Final = checks.example_pii_findings("HEAD", ("litellm/proxy",), repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert sorted((f.path, f.line_no) for f in findings) == [
        ("litellm/proxy/endpoints.py", 2),
        ("litellm/proxy/endpoints.py", 3),
    ]


@pytest.mark.parametrize("setting", ["diff.noprefix", "diff.mnemonicPrefix"])
def test_diff_prefix_settings_do_not_hide_added_lines(tmp_path: Path, setting: str) -> None:
    _init_repo(tmp_path)
    _git(tmp_path, "config", setting, "true")
    _write(tmp_path, "litellm/proxy/endpoints.py", '"""Doc"""\n')
    _commit_all(tmp_path)

    _write(tmp_path, "litellm/proxy/endpoints.py", f'"""Doc\nNew {PERSONAL_EMAIL}\n"""\n')
    findings: Final = checks.example_pii_findings("HEAD", ("litellm/proxy",), repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no) for f in findings] == [("litellm/proxy/endpoints.py", 2)]


def test_filenames_with_spaces_accents_tabs_and_quotes_are_checked(tmp_path: Path) -> None:
    names: Final = ("with space.py", "caf\u00e9.py", "tab\there.py", 'quote"name.py')
    _init_repo(tmp_path)
    for name in names:
        _write(tmp_path, f"litellm/proxy/{name}", '"""Doc"""\n')
    _commit_all(tmp_path)

    for name in names:
        _write(tmp_path, f"litellm/proxy/{name}", f'"""Doc\nNew {PERSONAL_EMAIL}\n"""\n')
        _write(tmp_path, f"litellm/proxy/new {name}", f'"""New {PERSONAL_EMAIL}"""\n')

    findings: Final = checks.example_pii_findings("HEAD", ("litellm/proxy",), repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    expected: Final = sorted(
        [(f"litellm/proxy/{name}", 2) for name in names]
        + [(f"litellm/proxy/new {name}", 1) for name in names]
    )
    assert sorted((f.path, f.line_no) for f in findings) == expected


def test_cli_output_does_not_repeat_flagged_values(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _commit_all(tmp_path)
    _write(
        tmp_path,
        "litellm/proxy/endpoints.py",
        f'"""{TEAM_EMAIL} {REAL_PHONE} {REAL_KEY}"""\n',
    )

    result: Final = subprocess.run(
        [sys.executable, "-I", str(SCRIPT_PATH), "--base=HEAD", f"--repo-root={tmp_path}", "litellm/proxy"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    combined: Final = result.stdout + result.stderr
    assert "example-pii (3):" in result.stdout
    for value in (TEAM_EMAIL, REAL_PHONE, REAL_KEY, REAL_KEY[3:]):
        assert value not in combined, value


def test_cli_reports_a_base_git_cannot_diff_against(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _commit_all(tmp_path)

    result: Final = subprocess.run(
        [sys.executable, "-I", str(SCRIPT_PATH), "--base=no-such-ref", f"--repo-root={tmp_path}"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "cannot diff against `no-such-ref`" in result.stderr


def test_python_files_anywhere_in_the_package_are_checked_and_other_files_are_not(tmp_path: Path) -> None:
    published: Final = (
        "litellm/enterprise/litellm_enterprise/proxy/audit_endpoints.py",
        "litellm/models/user.py",
        "litellm/router_strategy/complexity_router/config.py",
        "litellm/llms/vendor/chat.py",
    )
    unchecked: Final = (
        "tests/unit/test_vendor.py",
        "litellm/proxy/README.md",
        "litellm/vscode-extension/src/vscode.proposed.d.ts",
    )
    _init_repo(tmp_path)
    _commit_all(tmp_path)
    for rel_path in (*published, *unchecked):
        _write(tmp_path, rel_path, f'"""Contact {PERSONAL_EMAIL}"""\n')

    findings: Final = checks.example_pii_findings("HEAD", checks.DEFAULT_ROOTS, repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert sorted(f.path for f in findings) == sorted(published)


def test_non_utf8_bytes_in_a_changed_file_do_not_stop_the_check(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "litellm/proxy/rates.csv", "name\n")
    _write(tmp_path, "litellm/proxy/endpoints.py", '"""Doc"""\n')
    _commit_all(tmp_path)
    (tmp_path / "litellm/proxy/rates.csv").write_bytes(b"name\ncaf\xe9\n")
    _write(tmp_path, "litellm/proxy/endpoints.py", f'"""Doc\nNew {PERSONAL_EMAIL}\n"""\n')

    findings: Final = checks.example_pii_findings("HEAD", ("litellm/proxy",), repo_root=tmp_path)
    assert not isinstance(findings, checks.DiffError)
    assert [(f.path, f.line_no) for f in findings] == [("litellm/proxy/endpoints.py", 2)]
