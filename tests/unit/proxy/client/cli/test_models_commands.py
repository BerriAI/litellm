# stdlib imports
import json
import os
import time
from typing import Final
from unittest.mock import patch

import pytest

# third party imports
from click.testing import CliRunner


# local imports
from litellm.proxy.client.cli import cli
from litellm.proxy.client.cli.commands.models import (
    format_cost_per_1k_tokens,
    format_iso_datetime_str,
    format_timestamp,
)
from litellm.types.router import Deployment, updateDeployment


@pytest.fixture
def mock_client():
    """Fixture to create a mock client with common setup"""
    with patch("litellm.proxy.client.cli.commands.models.Client") as MockClient:
        yield MockClient


@pytest.fixture
def cli_runner():
    """Fixture for Click CLI runner"""
    return CliRunner()


@pytest.fixture(autouse=True)
def mock_env():
    """Fixture to set up environment variables for all tests"""
    with patch.dict(
        os.environ,
        {
            "LITELLM_PROXY_URL": "http://localhost:4000",
            "LITELLM_PROXY_API_KEY": "sk-test",
        },
    ):
        yield


@pytest.fixture
def mock_models_list(mock_client):
    """Fixture to set up common mocking pattern for models list tests"""
    mock_client.return_value.models.list.return_value = [
        {
            "id": "gpt-4o",
            "object": "model",
            "created": 1699848889,
            "owned_by": "organization-123",
        },
        {
            "id": "Claude-x",
            "object": "model",
            "created": 1699848890,
            "owned_by": "organization-456",
        },
        {
            "id": "azure-y",
            "object": "model",
            "created": 1699848890,
            "owned_by": "organization-789",
        },
    ]

    mock_client.assert_not_called()  # Ensure clean slate
    return mock_client


@pytest.fixture
def mock_models_info(mock_client):
    """Fixture to set up models info mock"""
    mock_client.return_value.models.info.return_value = [
        {
            "model_name": "gpt-4",
            "litellm_params": {"model": "gpt-4", "litellm_credential_name": "openai-1"},
            "model_info": {
                "id": "model-123",
                "created_at": "2025-04-29T21:31:43.843000+00:00",
                "updated_at": "2025-04-29T21:31:43.843000+00:00",
                "input_cost_per_token": 0.00001,
                "output_cost_per_token": 0.00002,
            },
        }
    ]

    mock_client.assert_not_called()
    return mock_client


@pytest.fixture
def force_utc_tz():
    """Fixture to force UTC timezone for tests that depend on system TZ."""
    old_tz = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    if hasattr(time, "tzset"):
        time.tzset()
    yield
    # Restore previous TZ
    if old_tz is not None:
        os.environ["TZ"] = old_tz
    else:
        if "TZ" in os.environ:
            del os.environ["TZ"]
    if hasattr(time, "tzset"):
        time.tzset()


def test_models_list_json_format(mock_models_list, cli_runner):
    """Test the models list command with JSON output format"""
    # Run the command
    result = cli_runner.invoke(cli, ["models", "list", "--format", "json"])

    # Check that the command succeeded
    assert result.exit_code == 0

    # Parse the output and verify it matches our mock data
    output_data = json.loads(result.output)
    assert [model["id"] for model in output_data] == ["azure-y", "Claude-x", "gpt-4o"]
    assert output_data == sorted(
        mock_models_list.return_value.models.list.return_value, key=lambda model: model["id"].casefold()
    )

    # Verify the client was called correctly
    mock_models_list.assert_called_once_with(base_url="http://localhost:4000", api_key="sk-test")
    mock_models_list.return_value.models.list.assert_called_once()


def test_models_list_table_format(mock_models_list, cli_runner):
    """Test the models list command with table output format"""
    # Run the command
    result = cli_runner.invoke(cli, ["models", "list"])

    # Check that the command succeeded
    assert result.exit_code == 0

    # Verify the output contains expected table elements
    assert "ID" in result.output
    assert "Object" in result.output
    assert "Created" in result.output
    assert "Owned By" in result.output
    assert result.output.index("azure-y") < result.output.index("Claude-x") < result.output.index("gpt-4o")
    assert "organization-123" in result.output
    assert format_timestamp(1699848889) in result.output

    # Verify the client was called correctly
    mock_models_list.assert_called_once_with(base_url="http://localhost:4000", api_key="sk-test")
    mock_models_list.return_value.models.list.assert_called_once()


@pytest.mark.parametrize("output_format", ["json", "table"])
def test_models_list_no_sort_preserves_proxy_order(mock_models_list, cli_runner, output_format):
    result: Final = cli_runner.invoke(cli, ["models", "list", "--no-sort", "--format", output_format])
    assert result.exit_code == 0
    if output_format == "json":
        assert json.loads(result.output) == mock_models_list.return_value.models.list.return_value
    else:
        assert result.output.index("gpt-4o") < result.output.index("Claude-x") < result.output.index("azure-y")


@pytest.mark.parametrize("output_format", ["json", "table"])
@pytest.mark.parametrize("models", [[], [{"object": "model"}, {"id": "z-model"}, {"id": "a-model"}]])
def test_models_list_empty_or_missing_id(mock_client, cli_runner, output_format, models):
    mock_client.return_value.models.list.return_value = models
    result: Final = cli_runner.invoke(cli, ["models", "list", "--sort", "--format", output_format])
    assert result.exit_code == 0
    if output_format == "json":
        assert json.loads(result.output) == sorted(models, key=lambda model: model.get("id", "").casefold())
    else:
        assert "Available Models" in result.output
        if models:
            assert result.output.index("a-model") < result.output.index("z-model")


def test_models_list_with_base_url(mock_models_list, cli_runner):
    """Test the models list command with custom base URL overriding env var"""
    custom_base_url = "http://custom.server:8000"

    # Run the command with custom base URL
    result = cli_runner.invoke(cli, ["--base-url", custom_base_url, "models", "list"])

    # Check that the command succeeded
    assert result.exit_code == 0

    # Verify the client was created with the custom base URL (overriding env var)
    mock_models_list.assert_called_once_with(
        base_url=custom_base_url,
        api_key="sk-test",  # Should still use env var for API key
    )


def test_models_list_with_api_key(mock_models_list, cli_runner):
    """Test the models list command with API key overriding env var"""
    custom_api_key = "custom-test-key"

    # Run the command with custom API key
    result = cli_runner.invoke(cli, ["--api-key", custom_api_key, "models", "list"])

    # Check that the command succeeded
    assert result.exit_code == 0

    # Verify the client was created with the custom API key (overriding env var)
    mock_models_list.assert_called_once_with(
        base_url="http://localhost:4000",  # Should still use env var for base URL
        api_key=custom_api_key,
    )


def test_models_list_error_handling(mock_client, cli_runner):
    """Test error handling in the models list command"""
    # Configure mock to raise an exception
    mock_client.return_value.models.list.side_effect = Exception("API Error")

    # Run the command
    result = cli_runner.invoke(cli, ["models", "list"])

    # Check that the command failed
    assert result.exit_code != 0
    assert "API Error" in str(result.exception)

    # Verify the client was created with env var values
    mock_client.assert_called_once_with(base_url="http://localhost:4000", api_key="sk-test")


def test_models_info_json_format(mock_models_info, cli_runner):
    """Test the models info command with JSON output format"""
    # Run the command
    result = cli_runner.invoke(cli, ["models", "info", "--format", "json"])

    # Check that the command succeeded
    assert result.exit_code == 0

    # Parse the output and verify it matches our mock data
    output_data = json.loads(result.output)
    assert output_data == mock_models_info.return_value.models.info.return_value

    # Verify the client was called correctly with env var values
    mock_models_info.assert_called_once_with(base_url="http://localhost:4000", api_key="sk-test")
    mock_models_info.return_value.models.info.assert_called_once()


def test_models_info_table_format(mock_models_info, cli_runner):
    """Test the models info command with table output format"""
    # Run the command with default columns
    result = cli_runner.invoke(cli, ["models", "info"])

    # Check that the command succeeded
    assert result.exit_code == 0

    # Verify the output contains expected table elements
    assert "Public Model" in result.output
    assert "Upstream Model" in result.output
    assert "Updated At" in result.output
    assert "gpt-4" in result.output
    assert "2025-04-29 21:31" in result.output

    # Verify seconds and microseconds are not shown
    assert "21:31:43" not in result.output
    assert "843000" not in result.output

    # Verify the client was called correctly with env var values
    mock_models_info.assert_called_once_with(base_url="http://localhost:4000", api_key="sk-test")
    mock_models_info.return_value.models.info.assert_called_once()


def test_models_import_only_models_matching_regex(tmp_path, mock_client, cli_runner):
    """Test the --only-models-matching-regex option for models import command"""
    # Prepare a YAML file with a mix of models
    yaml_content = {
        "model_list": [
            {
                "model_name": "gpt-4-model",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {"id": "id-1"},
            },
            {
                "model_name": "gpt-3.5-model",
                "litellm_params": {"model": "gpt-3.5-turbo"},
                "model_info": {"id": "id-2"},
            },
            {
                "model_name": "llama2-model",
                "litellm_params": {"model": "llama2"},
                "model_info": {"id": "id-3"},
            },
            {
                "model_name": "other-model",
                "litellm_params": {"model": "other"},
                "model_info": {"id": "id-4"},
            },
        ]
    }
    import yaml as pyyaml

    yaml_file = tmp_path / "models.yaml"
    with open(yaml_file, "w") as f:
        pyyaml.safe_dump(yaml_content, f)

    # Patch client.models.new to track calls
    mock_new = mock_client.return_value.models.new

    # Only match models containing 'gpt' in their litellm_params.model
    result = cli_runner.invoke(cli, ["models", "import", str(yaml_file), "--only-models-matching-regex", "gpt"])

    # Should succeed
    assert result.exit_code == 0
    # Only the two gpt models should be imported
    calls = [call.kwargs["model_params"]["model"] for call in mock_new.call_args_list]
    assert set(calls) == {"gpt-4", "gpt-3.5-turbo"}
    # Should not include llama2 or other
    assert "llama2" not in calls
    assert "other" not in calls
    # Output summary should mention the correct providers
    assert "gpt-4".split("-")[0] in result.output or "gpt" in result.output


def test_models_import_only_access_groups_matching_regex(tmp_path, mock_client, cli_runner):
    """Test the --only-access-groups-matching-regex option for models import command"""
    # Prepare a YAML file with a mix of models
    yaml_content = {
        "model_list": [
            {
                "model_name": "gpt-4-model",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {
                    "id": "id-1",
                    "access_groups": ["beta-models", "prod-models"],
                },
            },
            {
                "model_name": "gpt-3.5-model",
                "litellm_params": {"model": "gpt-3.5-turbo"},
                "model_info": {"id": "id-2", "access_groups": ["alpha-models"]},
            },
            {
                "model_name": "llama2-model",
                "litellm_params": {"model": "llama2"},
                "model_info": {"id": "id-3", "access_groups": ["beta-models"]},
            },
            {
                "model_name": "other-model",
                "litellm_params": {"model": "other"},
                "model_info": {"id": "id-4", "access_groups": ["other-group"]},
            },
            {
                "model_name": "no-access-group-model",
                "litellm_params": {"model": "no-access"},
                "model_info": {"id": "id-5"},
            },
        ]
    }
    import yaml as pyyaml

    yaml_file = tmp_path / "models.yaml"
    with open(yaml_file, "w") as f:
        pyyaml.safe_dump(yaml_content, f)

    # Patch client.models.new to track calls
    mock_new = mock_client.return_value.models.new

    # Only match models with access_groups containing 'beta'
    result = cli_runner.invoke(
        cli,
        [
            "models",
            "import",
            str(yaml_file),
            "--only-access-groups-matching-regex",
            "beta",
        ],
    )

    # Should succeed
    assert result.exit_code == 0
    # Only the two models with 'beta-models' in access_groups should be imported
    calls = [call.kwargs["model_params"]["model"] for call in mock_new.call_args_list]
    assert set(calls) == {"gpt-4", "llama2"}
    # Should not include gpt-3.5, other, or no-access
    assert "gpt-3.5-turbo" not in calls
    assert "other" not in calls
    assert "no-access" not in calls
    # Output summary should mention the correct providers
    assert "gpt-4".split("-")[0] in result.output or "gpt" in result.output


@pytest.mark.parametrize(
    "input_str,expected",
    [
        (None, ""),
        ("", ""),
        ("2024-05-01T12:34:56Z", "2024-05-01 12:34"),
        ("2024-05-01T12:34:56+00:00", "2024-05-01 12:34"),
        ("2024-05-01T12:34:56.123456+00:00", "2024-05-01 12:34"),
        ("2024-05-01T12:34:56.123456Z", "2024-05-01 12:34"),
        ("2024-05-01T12:34:56-04:00", "2024-05-01 12:34"),
        ("2024-05-01", "2024-05-01 00:00"),
        ("not-a-date", "not-a-date"),
    ],
)
def test_format_iso_datetime_str(input_str, expected):
    assert format_iso_datetime_str(input_str) == expected


@pytest.mark.parametrize(
    "input_val,expected",
    [
        (None, ""),
        (1699848889, "2023-11-13 04:14"),
        (1699848889.0, "2023-11-13 04:14"),
        ("not-a-timestamp", "not-a-timestamp"),
        ([1, 2, 3], "[1, 2, 3]"),
    ],
)
def test_format_timestamp(input_val, expected, force_utc_tz):
    actual = format_timestamp(input_val)
    if actual != expected:
        print(f"input: {input_val}, expected: {expected}, actual: {actual}")
    assert actual == expected


@pytest.mark.parametrize(
    "input_val,expected",
    [
        (None, ""),
        (0, "$0.0000"),
        (0.0, "$0.0000"),
        (0.00001, "$0.0100"),
        (0.00002, "$0.0200"),
        (1, "$1000.0000"),
        (1.5, "$1500.0000"),
        ("0.00001", "$0.0100"),
        ("1.5", "$1500.0000"),
        ("not-a-number", "not-a-number"),
        (1e-10, "$0.0000"),
    ],
)
def test_format_cost_per_1k_tokens(input_val, expected):
    actual = format_cost_per_1k_tokens(input_val)
    if actual != expected:
        print(f"input: {input_val}, expected: {expected}, actual: {actual}")
    assert actual == expected


def test_models_update_refuses_info_id_for_another_model(cli_runner):
    result = cli_runner.invoke(
        cli, ["models", "update", "model-123", "-p", "model=openai/gpt-4", "-i", "id=other-model"]
    )

    assert result.exit_code == 2, result.output
    assert "--info id=other-model does not match MODEL_ID model-123" in result.output


def test_models_update_reports_a_non_json_proxy_reply_as_a_failure_not_a_usage_error(mock_client, cli_runner):
    mock_client.return_value.models.update.side_effect = json.JSONDecodeError("Expecting value", "<html>", 0)

    result = cli_runner.invoke(cli, ["models", "update", "model-123", "-p", "model=openai/gpt-4"])

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, json.JSONDecodeError)


def test_models_update_sends_params_the_proxy_stores_with_their_json_type(mock_client, cli_runner):
    mock_client.return_value.models.update.return_value = {}

    result = cli_runner.invoke(
        cli,
        [
            "models",
            "update",
            "model-123",
            "-p",
            "temperature=0.7",
            "-p",
            "max_tokens=256",
            "-p",
            "logprobs=true",
            "-p",
            "max_completion_tokens=128",
            "-p",
            "stream=false",
            "-p",
            "stop=123",
            "-p",
            "user=42",
            "-p",
            'guardrailVersion="1"',
            "-p",
            "top_k=40",
            "-p",
            "aws_account_id=012345678901",
            "-p",
            "vertex_ai_project=123456789012",
            "-p",
            "offset=0",
            "-p",
            "top_a=0.5",
            "-p",
            "use_cache=true",
            "-p",
            "region=us-east-1",
            "-p",
            "api_version=2024",
            "-p",
            "rpm=9",
            "-p",
            'tags=["prod"]',
        ],
    )

    assert result.exit_code == 0, result.output
    sent = mock_client.return_value.models.update.call_args.kwargs["model_params"]
    stored = updateDeployment(litellm_params=sent, model_info={"id": "model-123"}).litellm_params
    assert stored is not None
    assert stored.model_dump(exclude_unset=True) == {
        "temperature": 0.7,
        "max_tokens": 256,
        "logprobs": True,
        "max_completion_tokens": 128,
        "stream": False,
        "stop": "123",
        "user": "42",
        "guardrailVersion": "1",
        "top_k": 40,
        "aws_account_id": "012345678901",
        "vertex_ai_project": "123456789012",
        "offset": 0,
        "top_a": 0.5,
        "use_cache": True,
        "region": "us-east-1",
        "api_version": "2024",
        "rpm": 9,
        "tags": ["prod"],
    }


def test_models_add_sends_params_the_proxy_stores_with_their_json_type(mock_client, cli_runner):
    mock_client.return_value.models.new.return_value = {}

    result = cli_runner.invoke(
        cli,
        [
            "models",
            "add",
            "gpt-5.6",
            "-p",
            "model=openai/gpt-5.6",
            "-p",
            "api_key=12345",
            "-p",
            "max_tokens=2048",
            "-p",
            "temperature=0.7",
            "-p",
            "stream=false",
            "-p",
            "stop=123",
            "-p",
            "top_k=40",
            "-p",
            "rpm=9",
            "-p",
            'tags=["prod"]',
            "-p",
            'vertex_credentials={"type": "service_account"}',
            "-p",
            'logit_bias={"50256": -100}',
            "-p",
            "custom_list=[1, 2]",
            "-p",
            "custom_text=[not json",
        ],
    )

    assert result.exit_code == 0, result.output
    sent = mock_client.return_value.models.new.call_args.kwargs["model_params"]
    stored = Deployment(model_name="gpt-5.6", litellm_params=sent).litellm_params
    assert stored.model_dump(exclude_unset=True) == {
        "model": "openai/gpt-5.6",
        "api_key": "12345",
        "max_tokens": 2048,
        "temperature": 0.7,
        "stream": False,
        "stop": "123",
        "top_k": 40,
        "rpm": 9,
        "tags": ["prod"],
        "vertex_credentials": '{"type": "service_account"}',
        "logit_bias": {"50256": -100},
        "custom_list": [1, 2],
        "custom_text": "[not json",
    }


@pytest.mark.parametrize("upstream", [(), ("-p", "model="), ("-p", 'model=""'), ("-p", "model= ")])
def test_models_add_refuses_a_model_without_its_upstream_model(mock_client, cli_runner, upstream):
    result = cli_runner.invoke(
        cli, ["models", "add", "gpt-6.1-sol", *upstream, "-p", "api_key=test-key", "-p", "max_tokens=2048"]
    )

    assert result.exit_code == 2, result.output
    assert "--param model=<provider>/<model> is required" in result.output
    assert "-p model=<provider>/gpt-6.1-sol" in result.output
    mock_client.return_value.models.new.assert_not_called()


@pytest.mark.parametrize(("command", "sender", "target"), [("add", "new", "gpt-6.1-sol"), ("update", "update", "model-123")])
def test_models_commands_send_an_environment_reference_for_a_true_false_chat_param_as_text(
    mock_client, cli_runner, command, sender, target
):
    getattr(mock_client.return_value.models, sender).return_value = {}

    result = cli_runner.invoke(
        cli, ["models", command, target, "-p", "model=openai/gpt-6.1-sol", "-p", "store=os.environ/MY_STORE"]
    )

    assert result.exit_code == 0, result.output
    sent = getattr(mock_client.return_value.models, sender).call_args.kwargs["model_params"]
    assert sent == {"model": "openai/gpt-6.1-sol", "store": "os.environ/MY_STORE"}


@pytest.mark.parametrize("value", ["os.environ/MY_MAX_TOKENS", "lots"])
def test_models_add_refuses_a_number_chat_param_that_is_not_a_number(mock_client, cli_runner, value):
    result = cli_runner.invoke(
        cli, ["models", "add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol", "-p", f"max_tokens={value}"]
    )

    assert result.exit_code == 2, result.output
    assert f"--param max_tokens={value} is not a valid value for max_tokens" in result.output
    mock_client.return_value.models.new.assert_not_called()


@pytest.mark.parametrize("value", ["maybe", "environ/MY_STORE"])
def test_models_add_refuses_a_true_false_chat_param_that_is_neither_nor_an_environment_reference(
    mock_client, cli_runner, value
):
    result = cli_runner.invoke(
        cli, ["models", "add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol", "-p", f"store={value}"]
    )

    assert result.exit_code == 2, result.output
    assert f"--param store={value} is not a valid value for store" in result.output
    mock_client.return_value.models.new.assert_not_called()


@pytest.mark.parametrize("value", ["warm", "nan"])
def test_models_update_refuses_a_chat_param_value_of_the_wrong_type(mock_client, cli_runner, value):
    result = cli_runner.invoke(cli, ["models", "update", "model-123", "-p", f"temperature={value}"])

    assert result.exit_code == 2, result.output
    assert f"--param temperature={value} is not a valid value for temperature" in result.output
    mock_client.return_value.models.update.assert_not_called()


_TOOL_CHOICE: Final = {"type": "function", "function": {"name": "get_weather"}}


@pytest.mark.parametrize(
    ("command", "sender"),
    [
        (["add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol"], "new"),
        (["update", "model-123"], "update"),
    ],
)
def test_models_json_params_go_out_parsed_unless_the_param_takes_only_text_or_is_an_encrypted_credential(
    mock_client, cli_runner, command, sender
):
    getattr(mock_client.return_value.models, sender).return_value = {}

    result = cli_runner.invoke(
        cli,
        [
            "models",
            *command,
            "-p",
            f"tool_choice={json.dumps(_TOOL_CHOICE)}",
            "-p",
            'stop=["END"]',
            "-p",
            'user={"id": 1}',
            "-p",
            'vertex_credentials={"type": "service_account"}',
            "-p",
            'api_key={"secret_name": "openai"}',
            "-p",
            "thinking=true",
            "-p",
            "custom_number=1e5",
        ],
    )

    assert result.exit_code == 0, result.output
    sent = getattr(mock_client.return_value.models, sender).call_args.kwargs["model_params"]
    assert {name: value for name, value in sent.items() if name != "model"} == {
        "tool_choice": _TOOL_CHOICE,
        "stop": ["END"],
        "user": '{"id": 1}',
        "vertex_credentials": '{"type": "service_account"}',
        "api_key": '{"secret_name": "openai"}',
        "thinking": True,
        "custom_number": 100000.0,
    }


@pytest.mark.parametrize("value", ['{"a": NaN}', "[Infinity]", "[1e400]", "1e400", "NaN"])
def test_models_add_sends_a_json_value_holding_a_non_finite_number_as_text(mock_client, cli_runner, value):
    mock_client.return_value.models.new.return_value = {}

    result = cli_runner.invoke(
        cli, ["models", "add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol", "-p", f"custom={value}"]
    )

    assert result.exit_code == 0, result.output
    sent = mock_client.return_value.models.new.call_args.kwargs["model_params"]
    assert json.loads(json.dumps(sent, allow_nan=False)) == {"model": "openai/gpt-6.1-sol", "custom": value}


def test_models_add_help_says_the_upstream_model_param_is_required(cli_runner):
    result = cli_runner.invoke(cli, ["models", "add", "--help"])

    assert result.exit_code == 0, result.output
    assert "-p model=<provider>/<model>" in " ".join(result.output.split())


@pytest.mark.parametrize(
    ("command", "sender"),
    [
        (["add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol"], "new"),
        (["update", "model-123"], "update"),
    ],
)
@pytest.mark.parametrize("name", ["custom_meta", "extra_headers", "tools", "tags", "user"])
def test_models_commands_refuse_a_bare_null(mock_client, cli_runner, command, sender, name):
    result = cli_runner.invoke(cli, ["models", *command, "-p", f"{name}=null"])

    assert result.exit_code == 2, result.output
    assert f"--param {name}=null is not supported" in result.output
    getattr(mock_client.return_value.models, sender).assert_not_called()


@pytest.mark.parametrize(
    ("name", "offers_text"),
    [
        ("max_tokens", False),
        ("input_cost_per_token", False),
        ("tags", False),
        ("model", False),
        ("user", True),
        ("custom_meta", True),
    ],
)
def test_models_update_suggests_the_text_null_only_for_params_that_take_text(mock_client, cli_runner, name, offers_text):
    result = cli_runner.invoke(cli, ["models", "update", "model-123", "-p", f"{name}=null"])

    assert result.exit_code == 2, result.output
    assert (f"-p {name}='\"null\"'" in result.output) is offers_text
    mock_client.return_value.models.update.assert_not_called()


@pytest.mark.parametrize(
    ("command", "sender"),
    [
        (["add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol"], "new"),
        (["update", "model-123"], "update"),
    ],
)
@pytest.mark.parametrize(("option", "raw"), [("--param", "max_tokens"), ("--info", "mode")])
def test_models_commands_refuse_an_option_without_key_value(mock_client, cli_runner, command, sender, option, raw):
    result = cli_runner.invoke(cli, ["models", *command, option, raw])

    assert result.exit_code == 2, result.output
    assert f"{option} {raw} needs key=value" in result.output
    getattr(mock_client.return_value.models, sender).assert_not_called()


def test_models_add_sends_a_quoted_null_as_text(mock_client, cli_runner):
    mock_client.return_value.models.new.return_value = {}

    result = cli_runner.invoke(
        cli, ["models", "add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol", "-p", 'custom_meta="null"']
    )

    assert result.exit_code == 0, result.output
    assert mock_client.return_value.models.new.call_args.kwargs["model_params"]["custom_meta"] == "null"


def test_models_add_keeps_a_secret_named_param_as_text_so_the_proxy_encrypts_and_masks_it(mock_client, cli_runner):
    mock_client.return_value.models.new.return_value = {}

    result = cli_runner.invoke(
        cli,
        [
            "models",
            "add",
            "gpt-6.1-sol",
            "-p",
            "model=openai/gpt-6.1-sol",
            "-p",
            "token=123456",
            "-p",
            "client_secret=true",
            "-p",
            'watsonx_credentials={"url": "https://watsonx.example"}',
            "-p",
            "seconds=8",
        ],
    )

    assert result.exit_code == 0, result.output
    sent = mock_client.return_value.models.new.call_args.kwargs["model_params"]
    assert {name: value for name, value in sent.items() if name != "model"} == {
        "token": "123456",
        "client_secret": "true",
        "watsonx_credentials": '{"url": "https://watsonx.example"}',
        "seconds": 8,
    }


@pytest.mark.parametrize(("value", "sent"), [("false", False), ("true", True), ("654321", "654321")])
def test_models_update_sends_a_secret_named_flag_as_a_boolean_and_other_values_as_text(
    mock_client, cli_runner, value, sent
):
    mock_client.return_value.models.update.return_value = {}

    result = cli_runner.invoke(cli, ["models", "update", "model-123", "-p", f"use_clientside_credentials={value}"])

    assert result.exit_code == 0, result.output
    assert mock_client.return_value.models.update.call_args.kwargs["model_params"] == {
        "use_clientside_credentials": sent
    }


@pytest.mark.parametrize("name", ["customPassword", "clientSecret", "apiToken"])
def test_models_add_keeps_a_camel_case_secret_named_param_as_text_so_the_proxy_encrypts_it(mock_client, cli_runner, name):
    mock_client.return_value.models.new.return_value = {}

    result = cli_runner.invoke(
        cli, ["models", "add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol", "-p", f"{name}=123456"]
    )

    assert result.exit_code == 0, result.output
    assert mock_client.return_value.models.new.call_args.kwargs["model_params"][name] == "123456"


def test_models_add_keeps_a_double_quoted_value_as_typed_without_its_quotes(mock_client, cli_runner):
    mock_client.return_value.models.new.return_value = {}

    result = cli_runner.invoke(
        cli,
        ["models", "add", "gpt-6.1-sol", "-p", "model=openai/gpt-6.1-sol", "-p", 'path="C:\\temp\\new"'],
    )

    assert result.exit_code == 0, result.output
    assert mock_client.return_value.models.new.call_args.kwargs["model_params"]["path"] == "C:\\temp\\new"
