from typing import Final
from unittest.mock import patch
from uuid import uuid4

from litellm._logging import verbose_proxy_logger
from litellm.proxy.auth.general_allowlists import configured_allowlist


def test_a_malformed_allowlist_matches_nothing_and_warns_once_naming_its_setting() -> None:
    setting: Final = f"allowlist_{uuid4().hex}"

    with patch.object(verbose_proxy_logger, "warning") as warning:
        assert configured_allowlist(setting, "/v1/chat/completions") == ()
        assert configured_allowlist(setting, "/v1/chat/completions") == ()

    assert warning.call_count == 1
    assert setting in warning.call_args.args


def test_a_list_of_strings_is_read_as_written_without_a_warning() -> None:
    with patch.object(verbose_proxy_logger, "warning") as warning:
        assert configured_allowlist(f"allowlist_{uuid4().hex}", ["10.0.0.1", "10.0.0.0/8"]) == (
            "10.0.0.1",
            "10.0.0.0/8",
        )

    warning.assert_not_called()
