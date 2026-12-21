import asyncio
import json
import tracemalloc
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, cast
from unittest.mock import Mock

import pytest
import respx
from openai.types.responses import ResponseFunctionToolCall
from openai.types.responses.response_create_params import ResponseInputParam
from openai.types.responses.response_function_web_search import (
    ActionFind,
    ActionOpenPage,
    ActionSearch,
    ActionSearchSource,
    ResponseFunctionWebSearch,
)
from pydantic import TypeAdapter

import litellm
from litellm.constants import CALLER_SESSION_ID_METADATA_KEY, PREVIOUS_RESPONSE_IDS_METADATA_KEY
from litellm.integrations.anthropic_cache_control_hook import MAX_CACHE_CONTROL_BLOCKS, AnthropicCacheControlHook
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.litellm_core_utils.tool_fields import DeferredTopLevelTool, NamespaceMember, chat_member_name
from litellm.litellm_core_utils.prompt_templates.factory import (
    _bedrock_converse_messages_pt,
    anthropic_messages_pt,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.responses.litellm_completion_transformation.reasoning_items import encode_thinking_blocks
from litellm.responses.litellm_completion_transformation.tool_search import tool_search_routing
from litellm.responses.litellm_completion_transformation.transformation import (
    TOOL_CALLS_CACHE,
    ChatCompletionSession,
    LiteLLMCompletionResponsesConfig,
    _tool_call_status,
    without_repeated_tool_call_turns,
)
from litellm.types.llms.base import HiddenParams
from litellm.types.llms.openai import AllMessageValues, ResponsesAPIOptionalRequestParams, ResponsesAPIResponse
from litellm.types.responses.main import OutputToolSearchCall, OutputToolSearchOutput, build_web_search_call
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    CompletionTokensDetailsWrapper,
    Function,
    Message,
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)
from tests.unit.proxy.conftest import httpx_transport


class TestLiteLLMCompletionResponsesConfig:
    def test_transform_input_file_item_to_file_item_with_file_id(self):
        """Test transformation of input_file item with file_id to Chat Completion file format"""
        # Setup
        input_item = {"type": "input_file", "file_id": "file-abc123xyz"}

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(input_item)

        # Assert
        expected = {"type": "file", "file": {"file_id": "file-abc123xyz"}}
        assert result == expected
        assert result["type"] == "file"
        assert result["file"]["file_id"] == "file-abc123xyz"

    def test_transform_input_file_item_to_file_item_with_file_data(self):
        """Test transformation of input_file item with file_data to Chat Completion file format"""
        # Setup
        file_data = "base64encodeddata"
        input_item = {"type": "input_file", "file_data": file_data}

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(input_item)

        # Assert
        expected = {"type": "file", "file": {"file_data": file_data}}
        assert result == expected
        assert result["type"] == "file"
        assert result["file"]["file_data"] == file_data

    def test_transform_input_file_item_to_file_item_with_both_fields(self):
        """Test transformation of input_file item with both file_id and file_data"""
        # Setup
        input_item = {
            "type": "input_file",
            "file_id": "file-abc123xyz",
            "file_data": "base64encodeddata",
        }

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(input_item)

        # Assert
        expected = {
            "type": "file",
            "file": {"file_id": "file-abc123xyz", "file_data": "base64encodeddata"},
        }
        assert result == expected
        assert result["type"] == "file"
        assert result["file"]["file_id"] == "file-abc123xyz"
        assert result["file"]["file_data"] == "base64encodeddata"

    def test_transform_input_file_item_to_file_item_empty_file_fields(self):
        """Test transformation of input_file item with no file_id or file_data"""
        # Setup
        input_item = {"type": "input_file"}

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(input_item)

        # Assert
        expected = {"type": "file", "file": {}}
        assert result == expected
        assert result["type"] == "file"
        assert result["file"] == {}

    def test_transform_input_file_item_to_file_item_ignores_other_fields(self):
        """Test that transformation only includes file_id and file_data, ignoring other fields"""
        # Setup
        input_item = {
            "type": "input_file",
            "file_id": "file-abc123xyz",
            "extra_field": "should_be_ignored",
            "another_field": 123,
        }

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(input_item)

        # Assert
        expected = {"type": "file", "file": {"file_id": "file-abc123xyz"}}
        assert result == expected
        assert "extra_field" not in result["file"]
        assert "another_field" not in result["file"]

    def test_transform_input_file_item_to_file_item_keeps_filename(self):
        """OpenAI rejects file_data with no filename beside it, so dropping it 400s the request"""
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(
            {
                "type": "input_file",
                "filename": "report.pdf",
                "file_data": "data:application/pdf;base64,JVBERi0=",
            }
        )
        assert result == {
            "type": "file",
            "file": {
                "file_data": "data:application/pdf;base64,JVBERi0=",
                "filename": "report.pdf",
            },
        }

    def test_transform_input_file_item_to_file_item_with_file_url(self):
        """file_url should be mapped to file_id for downstream URL handling"""
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(
            {"type": "input_file", "file_url": "https://example.com/doc.pdf"}
        )
        assert result == {
            "type": "file",
            "file": {"file_id": "https://example.com/doc.pdf"},
        }

    def test_transform_input_file_item_file_id_takes_precedence_over_file_url(self):
        """explicit file_id should not be overwritten by file_url"""
        result = LiteLLMCompletionResponsesConfig._transform_input_file_item_to_file_item(
            {
                "type": "input_file",
                "file_id": "file-abc123",
                "file_url": "https://example.com/doc.pdf",
            }
        )
        assert result == {"type": "file", "file": {"file_id": "file-abc123"}}

    def test_transform_input_image_item_to_image_item_with_image_url(self):
        """Test transformation of input_image item with image_url to Chat Completion image format"""
        # Setup
        image_url = "https://example.com/image.png"
        input_item = {"type": "input_image", "image_url": image_url, "detail": "high"}

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_image_item_to_image_item(input_item)

        # Assert
        expected = {
            "type": "image_url",
            "image_url": {"url": image_url, "detail": "high"},
        }
        assert result == expected
        assert result["type"] == "image_url"
        assert result["image_url"]["url"] == image_url
        assert result["image_url"]["detail"] == "high"

    def test_transform_input_image_item_to_image_item_with_image_data(self):
        """Test transformation of input_image item with image_url to Chat Completion image format"""
        # Setup
        image_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAA4AAAAOCAYAAAAfSC3RAAAMTWlDQ1BJQ0MgUHJvZmlsZQAASImVVwdYU1cbPndkQggQiICMsJcgMgPICGEFkD0EUQlJgDBiTAgqbqRYwbpFBEdFqyCKqwJSXKhVK0XBPYsDFaUWa3Er/wkBtPQfz/89z7n3ve/5znu+77vnjgMAvYsvleaimgDkSfJlsSEBrMnJKSxSDyAAJlADCBjHF8ilnOjoCABt+Px3e30N+kG77KDU+mf/fzUtoUguAACJhjhdKBfkQfwjAHiLQCrLB4Aohbz5rHypEq+DWEcGA4S4RokzVbhFidNV+NKgT3wsF+JHAJDV+XxZJgAafZBnFQgyoQ4dZgucJEKxBGJ/iH3z8mYIIV4EsQ30gXPSlfrs9K90Mv+mmT6iyednjmBVLoNGDhTLpbn8Of9nOf635eUqhuewhk09SxYaq8wZ1u1RzoxwJVaH+K0kPTIKYm0AUFwsHPRXYmaWIjRB5Y/aCORcWDN4pwE6UZ4bxxviY4X8wHCIDSHOkORGRgz5FGWIg5U+sH5ohTifFw+xHsQ1InlQ3JDPCdmM2OF5r2XIuJwh/ilfNhiDUv+zIieBo9LHtLNEvCF9zLEwKz4JYirEgQXixEiINSCOlOfEhQ/5pBZmcSOHfWSKWGUuFhDLRJKQAJU+Vp4hC44d8t+dJx/OHTuRJeZFDuHO/Kz4UFWtsEcC/mD8MBesTyThJAzriOSTI4ZzEYoCg1S542SRJCFOxeN60vyAWNVY3E6aGz3kjweIckOUvBnE8fKCuOGxBflwcar08RJpfnS8Kk68MpsfFq2KB98PIgAXBAIWUMCWDmaAbCBu723shVeqnmDABzKQCUTAYYgZHpE02COBxzhQCH6HSATkI+MCBntFoADyn0axSk48wqmODiBjqE+pkgMeQ5wHwkEuvFYMKklGIkgEjyAj/kdEfNgEMIdc2JT9/54fZr8wHMhEDDGK4RlZ9GFPYhAxkBhKDCba4ga4L+6NR8CjP2zOOBv3HM7jiz/hMaGD8IBwldBFuDldXCQbFeUk0AX1g4fqk/51fXArqOmGB+A+UB0q40zcADjgrnAeDu4HZ3aDLHcobmVVWKO0/5bBV3doyI/iREEpYyj+FJvRIzXsNNxGVJS1/ro+qljTR+rNHekZPT/3q+oL4Tl8tCf2LXYIO4udxM5jLVgjYGHHsSasDTuqxCMr7tHgihueLXYwnhyoM3rNfLmzykrKneqcepw+qvryRbPzlQ8jd4Z0jkycmZXP4sAvhojFkwgcx7GcnZzdAFB+f1Svt1cxg98VhNn2hVvyGwA+xwcGBn76woUdB+CAB3wlHPnC2bDhp0UNgHNHBApZgYrDlQcCfHPQ4dOnD4yBObCB+TgDd+AN/EEQCANRIB4kg2kw+iy4zmVgFpgHFoMSUAZWgfWgEmwF20EN2AsOgkbQAk6Cn8EFcAlcBbfh6ukGz0EfeA0+IAhCQmgIA9FHTBBLxB5xRtiILxKERCCxSDKShmQiEkSBzEOWIGXIGqQS2YbUIgeQI8hJ5DzSgdxE7iM9yJ/IexRD1VEd1Ai1QsejbJSDhqPx6FQ0E52JFqLF6Aq0Aq1G96AN6En0AnoV7UKfo/0YwNQwJmaKOWBsjItFYSlYBibDFmClWDlWjdVjzfA+X8a6sF7sHU7EGTgLd4ArOBRPwAX4THwBvhyvxGvwBvw0fhm/j/fhnwk0giHBnuBF4BEmEzIJswglhHLCTsJhwhn4LHUTXhOJRCbRmugBn8VkYjZxLnE5cTNxH/EEsYP4kNhPIpH0SfYkH1IUiU/KJ5WQNpL2kI6TOkndpLdkNbIJ2ZkcTE4hS8hF5HLybvIxcif5CfkDRZNiSfGiRFGElDmUlZQdlGbKRUo35QNVi2pN9aHGU7Opi6kV1HrqGeod6is1NTUzNU+1GDWx2iK1CrX9aufU7qu9U9dWt1PnqqeqK9RXqO9SP6F+U/0VjUazovnTUmj5tBW0Wtop2j3aWw2GhqMGT0OosVCjSqNBo1PjBZ1Ct6Rz6NPohfRy+iH6RXqvJkXTSpOryddcoFmleUTzuma/FkNrglaUVp7Wcq3dWue1nmqTtK20g7SF2sXa27VPaT9kYAxzBpchYCxh7GCcYXTrEHWsdXg62TplOnt12nX6dLV1XXUTdWfrVuke1e1iYkwrJo+Zy1zJPMi8xnw/xmgMZ4xozLIx9WM6x7zRG6vnryfSK9Xbp3dV770+Sz9IP0d/tX6j/l0D3MDOIMZglsEWgzMGvWN1xnqPFYwtHXtw7C1D1NDOMNZwruF2wzbDfiNjoxAjqdFGo1NGvcZMY3/jbON1xseMe0wYJr4mYpN1JsdNnrF0WRxWLquCdZrVZ2poGmqqMN1m2m76wczaLMGsyGyf2V1zqjnbPMN8nXmreZ+FicUki3kWdRa3LCmWbMssyw2WZy3fWFlbJVkttWq0emqtZ82zLrSus75jQ7Pxs5lpU21zxZZoy7bNsd1se8kOtXOzy7Krsrtoj9q724vtN9t3jCOM8xwnGVc97rqDugPHocChzuG+I9MxwrHIsdHxxXiL8SnjV48/O/6zk5tTrtMOp9sTtCeETSia0DzhT2c7Z4FzlfMVF5pLsMtClyaXl672riLXLa433Bhuk9yWurW6fXL3cJe517v3eFh4pHls8rjO1mFHs5ezz3kSPAM8F3q2eL7zcvfK9zro9Ye3g3eO927vpxOtJ4om7pj40MfMh++zzafLl+Wb5vu9b5efqR/fr9rvgb+5v9B/p/8Tji0nm7OH8yLAKUAWcDjgDdeLO597IhALDAksDWwP0g5KCKoMuhdsFpwZXBfcF+IWMjfkRCghNDx0deh1nhFPwKvl9YV5hM0POx2uHh4XXhn+IMIuQhbRPAmdFDZp7aQ7kZaRksjGKBDFi1obdTfaOnpm9E8xxJjomKqYx7ETYufFno1jxE2P2x33Oj4gfmX87QSbBEVCayI9MTWxNvFNUmDSmqSuyeMnz598IdkgWZzclEJKSUzZmdI/JWjK+indqW6pJanXplpPnT31/DSDabnTjk6nT+dPP5RGSEtK2532kR/Fr+b3p/PSN6X3CbiCDYLnQn/hOmGPyEe0RvQkwydjTcbTTJ/MtZk9WX5Z5Vm9Yq64UvwyOzR7a/abnKicXTkDuUm5+/LIeWl5RyTakhzJ6RnGM2bP6JDaS0ukXTO9Zq6f2ScLl+2UI/Kp8qZ8Hfij36awUXyjuF/gW1BV8HZW4qxDs7VmS2a3zbGbs2zOk8Lgwh/m4nMFc1vnmc5bPO/+fM78bQuQBekLWheaLyxe2L0oZFHNYurinMW/FjkVrSn6a0nSkuZio+JFxQ+/CfmmrkSjRFZyfan30q3f4t+Kv21f5rJs47LPpcLSX8qcysrLPi4XLP/luwnfVXw3sCJjRftK95VbVhFXSVZdW+23umaN1prCNQ/XTlrbsI61rnTdX+unrz9f7lq+dQN1g2JDV0VERdNGi42rNn6szKq8WhVQtW+T4aZlm95sFm7u3OK/pX6r0dayre+/F39/Y1vItoZqq+ry7cTtBdsf70jccfYH9g+1Ow12lu38tEuyq6smtuZ0rUdt7W7D3Svr0DpFXc+e1D2X9gbubap3qN+2j7mvbD/Yr9j/7EDagWsHww+2HmIfqv/R8sdNhxmHSxuQhjkNfY1ZjV1NyU0dR8KOtDZ7Nx/+yfGnXS2mLVVHdY+uPEY9Vnxs4Hjh8f4T0hO9JzNPPmyd3nr71ORTV07HnG4/E37m3M/BP586yzl7/JzPuZbzXueP/ML+pfGC+4WGNre2w7+6/Xq43b294aLHxaZLnpeaOyZ2HOv06zx5OfDyz1d4Vy5cjbzacS3h2o3rqde7bghvPL2Ze/PlrYJbH24vukO4U3pX8275PcN71b/Z/ravy73r6P3A+20P4h7cfih4+PyR/NHH7uLHtMflT0ye1D51ftrSE9xz6dmUZ93Ppc8/9Jb8rvX7phc2L378w/+Ptr7Jfd0vZS8H/lz+Sv/Vrr9c/2rtj+6/9zrv9Yc3pW/139a8Y787+z7p/ZMPsz6SPlZ8sv3U/Dn8852BvIEBKV/GH/wVwIBya5MBwJ+7AKAlA8CA+0bqFNX+cNAQ1Z52EIH/hFV7yEFzB6Ae/tPH9MK/m+sA7N8BgBXUp6cCEE0DIN4ToC4uI214Lze471QaEe4Nvo/8lJ6XDv6NqfakX8U9+gyUqq5g9PlfxcODBS7Lae4AAACKZVhJZk1NACoAAAAIAAQBGgAFAAAAAQAAAD4BGwAFAAAAAQAAAEYBKAADAAAAAQACAACHaQAEAAAAAQAAAE4AAAAAAAAAkAAAAAEAAACQAAAAAQADkoYABwAAABIAAAB4oAIABAAAAAEAAAAOoAMABAAAAAEAAAAOAAAAAEFTQ0lJAAAAU2NyZWVuc2hvdDaPMpgAAAAJcEhZcwAAFiUAABYlAUlSJPAAAAHUaVRYdFhNTDpjb20uYWRvYmUueG1wAAAAAAA8eDp4bXBtZXRhIHhtbG5zOng9ImFkb2JlOm5zOm1ldGEvIiB4OnhtcHRrPSJYTVAgQ29yZSA2LjAuMCI+CiAgIDxyZGY6UkRGIHhtbG5zOnJkZj0iaHR0cDovL3d3dy53My5vcmcvMTk5OS8wMi8yMi1yZGYtc3ludGF4LW5zIyI+CiAgICAgIDxyZGY6RGVzY3JpcHRpb24gcmRmOmFib3V0PSIiCiAgICAgICAgICAgIHhtbG5zOmV4aWY9Imh0dHA6Ly9ucy5hZG9iZS5jb20vZXhpZi8xLjAvIj4KICAgICAgICAgPGV4aWY6UGl4ZWxZRGltZW5zaW9uPjE0PC9leGlmOlBpeGVsWURpbWVuc2lvbj4KICAgICAgICAgPGV4aWY6UGl4ZWxYRGltZW5zaW9uPjE0PC9leGlmOlBpeGVsWERpbWVuc2lvbj4KICAgICAgICAgPGV4aWY6VXNlckNvbW1lbnQ+U2NyZWVuc2hvdDwvZXhpZjpVc2VyQ29tbWVudD4KICAgICAgPC9yZGY6RGVzY3JpcHRpb24+CiAgIDwvcmRmOlJERj4KPC94OnhtcG1ldGE+Cjh4oDkAAAAcaURPVAAAAAIAAAAAAAAABwAAACgAAAAHAAAABwAAAE3Fs0eqAAAAGUlEQVQ4EWLkExT7z0AGYBzViDvUyA4cAAAAAP//YUvjIgAAABZJREFUY+QTFPvPQAZgHNWIO9TIDhwA/sQQ53tmETgAAAAASUVORK5CYII="
        input_item = {"type": "input_image", "image_url": image_url, "detail": "high"}

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_image_item_to_image_item(input_item)

        # Assert
        expected = {
            "type": "image_url",
            "image_url": {"url": image_url, "detail": "high"},
        }
        assert result == expected
        assert result["type"] == "image_url"
        assert result["image_url"]["url"] == image_url
        assert result["image_url"]["detail"] == "high"

    def test_transform_input_image_item_to_image_item_without_detail(self):
        """Test transformation of input_image item with no detail"""
        # Setup
        image_url = "https://example.com/image.png"
        input_item = {"type": "input_image", "image_url": image_url}

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_image_item_to_image_item(input_item)

        # Assert
        expected = {
            "type": "image_url",
            "image_url": {"url": image_url, "detail": "auto"},
        }
        assert result == expected
        assert result["type"] == "image_url"
        assert result["image_url"]["url"] == image_url
        assert result["image_url"]["detail"] == "auto"

    def test_transform_input_image_item_to_image_item_empty_image_fields(self):
        """Test transformation of input_image item with no image_url or detail"""
        # Setup
        input_item = {"type": "input_image"}

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_image_item_to_image_item(input_item)

        # Assert
        expected = {"type": "image_url", "image_url": {"url": "", "detail": "auto"}}
        assert result == expected
        assert result["type"] == "image_url"
        assert LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(
            [input_item, {"type": "input_file"}]
        ) == [expected, {"type": "file", "file": {}}]

    def test_transform_input_image_item_to_image_item_ignores_other_fields(self):
        """Test transformation of input_image item with other fields"""
        # Setup
        input_item = {
            "type": "input_image",
            "image_url": "https://example.com/image.png",
            "extra_field": "should_be_ignored",
            "another_field": 123,
        }

        # Execute
        result = LiteLLMCompletionResponsesConfig._transform_input_image_item_to_image_item(input_item)

        # Assert
        expected = {
            "type": "image_url",
            "image_url": {"url": "https://example.com/image.png", "detail": "auto"},
        }
        assert result == expected
        assert result["type"] == "image_url"
        assert result["image_url"]["url"] == "https://example.com/image.png"
        assert result["image_url"]["detail"] == "auto"
        assert "extra_field" not in result
        assert "another_field" not in result

    @pytest.mark.parametrize(
        ("item", "expected"),
        [
            pytest.param(
                {"type": "input_image", "image_url": "s3://media-bucket/dir/cat.png", "bucket_owner": "111122223333"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "s3://media-bucket/dir/cat.png",
                        "detail": "auto",
                        "bucket_owner": "111122223333",
                    },
                },
                id="input-image",
            ),
            pytest.param(
                {
                    "type": "input_image",
                    "image_url": {"url": "s3://media-bucket/dir/cat.png", "bucket_owner": "111122223333"},
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "s3://media-bucket/dir/cat.png",
                        "detail": "auto",
                        "bucket_owner": "111122223333",
                    },
                },
                id="input-image-nested-url",
            ),
            pytest.param(
                {"type": "input_file", "file_id": "s3://media-bucket/docs/report.pdf", "bucket_owner": "111122223333"},
                {
                    "type": "file",
                    "file": {"file_id": "s3://media-bucket/docs/report.pdf", "bucket_owner": "111122223333"},
                },
                id="input-file",
            ),
            pytest.param(
                {"type": "input_image", "image_url": "s3://media-bucket/dir/cat.png", "bucket_owner": 111122223333},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "s3://media-bucket/dir/cat.png",
                        "detail": "auto",
                        "bucket_owner": 111122223333,
                    },
                },
                id="input-image-owner-left-for-bedrock-to-check",
            ),
            pytest.param(
                {
                    "type": "input_image",
                    "image_url": {"url": "s3://media-bucket/dir/cat.png", "bucket_owner": ""},
                    "bucket_owner": "111122223333",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "s3://media-bucket/dir/cat.png", "detail": "auto", "bucket_owner": ""},
                },
                id="input-image-empty-owner-left-for-bedrock-to-check",
            ),
        ],
    )
    def test_transform_input_media_item_keeps_bucket_owner(self, item: Mapping[str, object], expected: object):
        assert LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content([item]) == [
            expected
        ]

    @pytest.mark.parametrize(
        ("item", "expected"),
        [
            pytest.param(
                {"type": "input_image", "image_url": "data:image/png;base64,AA", "bucket_owner": "111122223333"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA", "detail": "auto"}},
                id="data-url-image",
            ),
            pytest.param(
                {"type": "input_image", "image_url": "https://example.test/cat.png", "bucket_owner": 111122223333},
                {"type": "image_url", "image_url": {"url": "https://example.test/cat.png", "detail": "auto"}},
                id="https-image-with-an-int-owner",
            ),
            pytest.param(
                {
                    "type": "input_file",
                    "file_data": "data:application/pdf;base64,AA",
                    "bucket_owner": ["111122223333"],
                },
                {"type": "file", "file": {"file_data": "data:application/pdf;base64,AA"}},
                id="data-url-file-with-a-list-owner",
            ),
        ],
    )
    def test_transform_input_media_item_drops_bucket_owner_off_s3(self, item: Mapping[str, object], expected: object):
        assert LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content([item]) == [
            expected
        ]

    def test_transform_chat_completion_response_with_reasoning_content(self):
        """Test that reasoning content is preserved in the full transformation pipeline"""
        # Setup
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="The answer is 42.",
                        role="assistant",
                        reasoning_content="Let me think about this step by step. The question asks for the meaning of life, and according to The Hitchhiker's Guide to the Galaxy, the answer is 42.",
                    ),
                )
            ],
        )

        # Execute
        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="What is the meaning of life?",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        # Assert
        assert hasattr(responses_api_response, "output")
        assert len(responses_api_response.output) >= 2

        reasoning_items = [item for item in responses_api_response.output if item.type == "reasoning"]
        assert len(reasoning_items) == 1, "Should have exactly one reasoning item"

        reasoning_item = reasoning_items[0]
        # Note: ID auto-generation was disabled, so reasoning items may not have IDs
        # Only assert ID format if an ID is present
        if hasattr(reasoning_item, "id") and reasoning_item.id:
            assert reasoning_item.id.startswith("rs_"), f"Expected ID to start with 'rs_', got: {reasoning_item.id}"
        assert reasoning_item.status == "completed"
        assert reasoning_item.role == "assistant"
        assert len(reasoning_item.content) == 1
        assert reasoning_item.content[0].type == "output_text"
        assert "step by step" in reasoning_item.content[0].text
        assert "42" in reasoning_item.content[0].text

        message_items = [item for item in responses_api_response.output if item.type == "message"]
        assert len(message_items) == 1, "Should have exactly one message item"

        message_item = message_items[0]
        assert message_item.content[0].text == "The answer is 42."

    def test_transform_chat_completion_response_without_reasoning_content(self):
        """Test that transformation works normally when no reasoning content is present"""
        # Setup
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="Just a regular answer.",
                        role="assistant",
                    ),
                )
            ],
        )

        # Execute
        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="A simple question?",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        # Assert
        reasoning_items = [item for item in responses_api_response.output if item.type == "reasoning"]
        assert len(reasoning_items) == 0, "Should have no reasoning items"

        message_items = [item for item in responses_api_response.output if item.type == "message"]
        assert len(message_items) == 1, "Should have exactly one message item"
        assert message_items[0].content[0].text == "Just a regular answer."
        assert responses_api_response.object == "response"

    def test_transform_chat_completion_response_multiple_choices_with_reasoning(self):
        """Test that only reasoning from first choice is included when multiple choices exist"""
        # Setup
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="First answer.",
                        role="assistant",
                        reasoning_content="First reasoning process.",
                    ),
                ),
                Choices(
                    finish_reason="stop",
                    index=1,
                    message=Message(
                        content="Second answer.",
                        role="assistant",
                        reasoning_content="Second reasoning process.",
                    ),
                ),
            ],
        )

        # Execute
        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="A question with multiple answers?",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        # Assert
        reasoning_items = [item for item in responses_api_response.output if item.type == "reasoning"]
        assert len(reasoning_items) == 1, "Should have exactly one reasoning item"
        assert reasoning_items[0].content[0].text == "First reasoning process."

        message_items = [item for item in responses_api_response.output if item.type == "message"]
        assert len(message_items) == 2, "Should have two message items"

    def test_signature_only_thinking_block_still_emits_reasoning_item(self):
        response = ModelResponse(
            id="test-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="10",
                        role="assistant",
                        reasoning_content="",
                        thinking_blocks=[{"type": "thinking", "thinking": "", "signature": "signature-payload"}],
                    ),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Test input",
                responses_api_request={},
                chat_completion_response=response,
            )
        )

        reasoning_items = [item for item in responses_api_response.output if item.type == "reasoning"]
        assert len(reasoning_items) == 1, "Signature-only thinking should still surface a reasoning item"
        assert reasoning_items[0].content == []
        assert "signature-payload" in reasoning_items[0].encrypted_content

    def test_redacted_thinking_block_preserved_as_encrypted_content(self):
        response = ModelResponse(
            id="test-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="10",
                        role="assistant",
                        thinking_blocks=[{"type": "redacted_thinking", "data": "redacted-payload"}],
                    ),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Test input",
                responses_api_request={},
                chat_completion_response=response,
            )
        )

        reasoning_items = [item for item in responses_api_response.output if item.type == "reasoning"]
        assert len(reasoning_items) == 1
        assert "redacted-payload" in reasoning_items[0].encrypted_content

    def test_visible_thinking_keeps_text_and_signature(self):
        response = ModelResponse(
            id="test-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="10",
                        role="assistant",
                        reasoning_content="counting the primes",
                        thinking_blocks=[{"type": "thinking", "thinking": "counting the primes", "signature": "sig"}],
                    ),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Test input",
                responses_api_request={},
                chat_completion_response=response,
            )
        )

        reasoning_items = [item for item in responses_api_response.output if item.type == "reasoning"]
        assert len(reasoning_items) == 1
        assert reasoning_items[0].content[0].text == "counting the primes"
        assert "sig" in reasoning_items[0].encrypted_content

    def test_transform_chat_completion_response_status_with_stop(self):
        """
        Test that transforming a chat completion response with 'stop' finish_reason
        results in 'completed' status in the responses API response.

        This is the main test case for GitHub issue #15714.
        """
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-2.5-flash-preview-09-2025",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="That's completely fine! How can I help you with your test?",
                        role="assistant",
                    ),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="this is a test",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        assert responses_api_response.status == "completed"
        assert responses_api_response.status in [
            "completed",
            "failed",
            "in_progress",
            "cancelled",
            "queued",
            "incomplete",
        ]

    def test_transform_chat_completion_response_output_item_status(self):
        """
        Test that output items in the transformed response also have valid status values.

        This verifies the fix for GitHub issue #15714.
        """
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-2.5-flash-preview-09-2025",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="Test message",
                        role="assistant",
                    ),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="this is a test",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        message_items = [item for item in responses_api_response.output if item.type == "message"]
        assert len(message_items) > 0

        for item in message_items:
            assert item.status in [
                "completed",
                "failed",
                "in_progress",
                "cancelled",
                "queued",
                "incomplete",
            ]
            assert item.status != "stop"

    def test_transform_chat_completion_response_status_with_refusal(self):
        """
        `finish_reason=refusal` should map to `status=incomplete` in Responses API.
        """
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-sonnet-4-5",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="refusal",
                    index=0,
                    message=Message(
                        content="",
                        role="assistant",
                    ),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="this is a test",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        assert responses_api_response.status == "incomplete"

    def test_tool_call_only_response_emits_no_null_text_message_item(self):
        """A tool-calls-only turn (message content None, e.g. from Anthropic)
        must not emit a message output item whose output_text has text null.
        OpenAI rejects such an item on replay with
        "Invalid type for 'input[..].content[..].text': expected a string, but
        got null instead." Native OpenAI tool-only turns carry no message item."""
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-sonnet-4-5",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="toolu_01OnlyToolCall",
                                type="function",
                                function=Function(name="get_weather", arguments='{"city": "SF"}'),
                            )
                        ],
                    ),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="what's the weather in SF?",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        output_types = [item.type for item in responses_api_response.output]
        assert "message" not in output_types
        assert "function_call" in output_types

    def test_cited_tool_call_only_response_keeps_its_citations_in_a_message_item(self) -> None:
        citation: Final = {"start_index": 0, "end_index": 0, "url": "https://example.com", "title": "Example"}
        chat_completion_response: Final = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-3.8-flash",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        annotations=[{"type": "url_citation", "url_citation": citation}],
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_cited",
                                type="function",
                                function=Function(name="save_museum", arguments='{"name": "Louvre"}'),
                            )
                        ],
                    ),
                )
            ],
        )

        responses_api_response: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="which museum?",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        output: Final = responses_api_response.output
        assert [item.type for item in output] == ["message", "function_call"]
        assert output[0].content[0].text == ""
        assert [annotation.url for annotation in output[0].content[0].annotations] == [citation["url"]]

    def test_content_bearing_response_still_emits_message_item(self):
        """Turns with real text content must keep their message output item."""
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-sonnet-4-5",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="It is sunny.", role="assistant"),
                )
            ],
        )

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="what's the weather in SF?",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        message_items = [item for item in responses_api_response.output if item.type == "message"]
        assert len(message_items) == 1
        assert message_items[0].content[0].text == "It is sunny."

    def test_transform_chat_completion_response_preserves_hidden_params(self):
        """Test that _hidden_params from chat completion response are preserved in responses API response"""
        # Setup
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="Test response",
                        role="assistant",
                    ),
                )
            ],
        )
        # Set hidden params on the chat completion response
        chat_completion_response._hidden_params = {
            "model_id": "abc123",
            "cache_key": "some-cache-key",
            "custom_llm_provider": "openai",
        }

        # Execute
        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Test",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        # Assert
        assert hasattr(responses_api_response, "_hidden_params")
        assert responses_api_response._hidden_params == {
            "model_id": "abc123",
            "cache_key": "some-cache-key",
            "custom_llm_provider": "openai",
        }

    @pytest.mark.parametrize(
        "storage",
        [
            HiddenParams(model_id="m1", provider_specific_fields={"k": "v"}),
            {"model_id": "m1", "provider_specific_fields": {"k": "v"}},
        ],
    )
    def test_transform_chat_completion_response_preserves_hidden_params_storage_identity(
        self, storage: dict[str, object] | HiddenParams
    ) -> None:
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Test response", role="assistant"),
                )
            ],
        )
        setattr(chat_completion_response, HIDDEN_PARAMS_ATTR, storage)

        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Test",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        assert getattr(responses_api_response, HIDDEN_PARAMS_ATTR) is storage
        assert responses_api_response.hidden_params["model_id"] == "m1"
        assert responses_api_response.provider_specific_fields == {"k": "v"}

    def test_transform_chat_completion_response_handles_missing_hidden_params(self):
        """Test that missing _hidden_params defaults to empty dict"""
        # Setup - no _hidden_params set
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="test-model",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content="Test response",
                        role="assistant",
                    ),
                )
            ],
        )

        # Execute
        responses_api_response = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Test",
                responses_api_request={},
                chat_completion_response=chat_completion_response,
            )
        )

        # Assert - should default to empty dict
        assert hasattr(responses_api_response, "_hidden_params")
        assert responses_api_response._hidden_params == {}

    def test_transform_chat_completion_response_restores_namespace_tool_call(self):
        tool_call_id = "call_namespace_restore"
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-3.1-pro-preview-customtools",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id=tool_call_id,
                                type="function",
                                function=Function(
                                    name="collaboration__spawn_agent",
                                    arguments='{"message":"hello"}',
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        try:
            responses_api_response = (
                LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                    request_input="Spawn an agent",
                    responses_api_request={
                        "tools": [
                            {
                                "type": "namespace",
                                "name": "collaboration",
                                "tools": [
                                    {
                                        "type": "function",
                                        "name": "spawn_agent",
                                        "parameters": {
                                            "type": "object",
                                            "properties": {},
                                        },
                                    }
                                ],
                            }
                        ]
                    },
                    chat_completion_response=chat_completion_response,
                )
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        tool_calls = [item for item in responses_api_response.output if item.type == "function_call"]
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "spawn_agent"
        assert tool_calls[0].namespace == "collaboration"
        assert tool_calls[0].arguments == '{"message":"hello"}'

    def test_namespace_member_past_64_characters_round_trips_through_a_chat_name_within_64(self):
        namespace = "mcp__codex_apps__codex_document_control"
        member = "_get_document_tool_schemas"
        sibling = "_get_document_tool_schemas_v2"
        request_tools = [
            {
                "type": "namespace",
                "name": namespace,
                "description": "Document control",
                "tools": [
                    {"type": "function", "name": name, "parameters": {"type": "object", "properties": {}}}
                    for name in (member, sibling)
                ],
            }
        ]
        chat_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=request_tools
        )
        chat_names = [tool["function"]["name"] for tool in chat_tools]
        assert len(f"{namespace}__{member}") > 64
        assert all(len(name) <= 64 for name in chat_names)
        assert len(set(chat_names)) == 2

        echoed = LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
            function_call={
                "type": "function_call",
                "name": member,
                "namespace": namespace,
                "call_id": "call_echo",
                "arguments": "{}",
            }
        )
        assert echoed[0]["tool_calls"][0]["function"]["name"] == chat_names[0]

        tool_call_id = "call_long_namespace_member"
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="muse-ember-1.0",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id=tool_call_id,
                                type="function",
                                function=Function(name=chat_names[0], arguments="{}"),
                            )
                        ],
                    ),
                )
            ],
        )
        try:
            responses_api_response = (
                LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                    request_input="List the document tools",
                    responses_api_request={"tools": request_tools},
                    chat_completion_response=chat_completion_response,
                )
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        tool_calls = [item for item in responses_api_response.output if item.type == "function_call"]
        assert [(call.namespace, call.name) for call in tool_calls] == [(namespace, member)]

    def test_forced_tool_choice_on_a_namespace_member_past_64_characters_names_its_chat_tool(self) -> None:
        namespace: Final = "mcp__codex_apps__codex_document_control"
        member: Final = "_get_document_tool_schemas"
        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="azure_ai/grok-4.3",
            input="Fetch the document tool schemas",
            responses_api_request={
                "tools": [
                    {
                        "type": "namespace",
                        "name": namespace,
                        "description": "Document control",
                        "tools": [
                            {"type": "function", "name": member, "parameters": {"type": "object", "properties": {}}}
                        ],
                    }
                ],
                "tool_choice": {"type": "function", "name": f"{namespace}__{member}"},
            },
            custom_llm_provider="azure_ai",
        )

        declared_names: Final = [tool["function"]["name"] for tool in result["tools"]]
        assert len(declared_names[0]) <= 64
        assert result["tool_choice"] == {"type": "function", "function": {"name": declared_names[0]}}

    def test_replayed_function_call_with_a_joined_name_past_64_characters_names_its_chat_tool(self) -> None:
        namespace: Final = "mcp__codex_apps__codex_document_control"
        member: Final = "_get_document_tool_schemas"
        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic/claude-haiku-5-5",
            input=[
                {"type": "message", "role": "user", "content": "Fetch the document tool schemas"},
                {
                    "type": "function_call",
                    "name": f"{namespace}__{member}",
                    "call_id": "call_flattened_history",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_flattened_history", "output": "[]"},
            ],
            responses_api_request={
                "tools": [
                    {
                        "type": "namespace",
                        "name": namespace,
                        "description": "Document control",
                        "tools": [
                            {"type": "function", "name": member, "parameters": {"type": "object", "properties": {}}}
                        ],
                    }
                ]
            },
            custom_llm_provider="anthropic",
        )

        declared_names: Final = [tool["function"]["name"] for tool in result["tools"]]
        replayed_names: Final = [
            call["function"]["name"] for message in result["messages"] for call in message.get("tool_calls") or ()
        ]
        assert len(declared_names[0]) <= 64
        assert replayed_names == declared_names

    def test_transform_tools_rejects_a_top_level_function_named_like_a_namespace_member_past_64_characters(
        self,
    ) -> None:
        namespace: Final = "mcp__codex_apps__codex_document_control"
        member: Final = "_get_document_tool_schemas"
        with pytest.raises(
            litellm.BadRequestError,
            match=f"Top-level function names conflict with flattened namespace tools: {namespace}__{member}",
        ) as exc_info:
            LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
                tools=[
                    {"type": "function", "name": f"{namespace}__{member}", "parameters": {"type": "object"}},
                    {
                        "type": "namespace",
                        "name": namespace,
                        "tools": [{"type": "function", "name": member, "parameters": {"type": "object"}}],
                    },
                ]
            )
        assert exc_info.value.status_code == 400

    def test_transform_tools_rejects_a_namespace_member_named_like_another_members_shortened_name(self) -> None:
        namespace: Final = "mcp__codex_apps__codex_document_control"
        long_member: Final = "_get_document_tool_schemas"
        shortened: Final = chat_member_name(namespace, long_member)
        with pytest.raises(litellm.BadRequestError, match=f"Flattened namespace tools share a name: {shortened}"):
            LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
                tools=[
                    {
                        "type": "namespace",
                        "name": namespace,
                        "tools": [
                            {"type": "function", "name": long_member, "parameters": {"type": "object"}},
                            {
                                "type": "function",
                                "name": shortened.removeprefix(f"{namespace}__"),
                                "parameters": {"type": "object"},
                            },
                        ],
                    },
                ]
            )

    def test_transform_chat_completion_response_deferred_top_level_tool_call_has_namespace_equal_to_name(self):
        """A deferred top-level function (defer_loading=True) comes back with namespace == name,
        the shape the OpenAI Agents SDK reserves for it. Without it the SDK raises
        "Tool get_reporting_categories not found" after a native tool search."""
        tool_call_id = "call_deferred_top_level"
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="bedrock/invoke/anthropic.claude-opus-5",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id=tool_call_id,
                                type="function",
                                function=Function(name="get_reporting_categories", arguments='{"market":"TR-TITCK"}'),
                            )
                        ],
                    ),
                )
            ],
        )

        try:
            responses_api_response = (
                LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                    request_input="Is CHG-TR-0042 Type IB in TR-TITCK?",
                    responses_api_request={
                        "tools": [
                            {
                                "type": "function",
                                "name": "get_reporting_categories",
                                "defer_loading": True,
                                "parameters": {"type": "object", "properties": {"market": {"type": "string"}}},
                            }
                        ]
                    },
                    chat_completion_response=chat_completion_response,
                )
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        tool_calls = [item for item in responses_api_response.output if item.type == "function_call"]
        assert [(c.name, c.namespace, c.arguments) for c in tool_calls] == [
            ("get_reporting_categories", "get_reporting_categories", '{"market":"TR-TITCK"}')
        ]

    def test_transform_chat_completion_response_tool_loaded_by_client_side_search_has_namespace_equal_to_name(self):
        """A deferred tool the client's own tool search loaded is still a deferred top-level tool to the
        Agents SDK, so its call comes back as namespace == name through the client-search bridge too."""
        from litellm.responses.litellm_completion_transformation.client_tool_search import bridge_client_tool_search

        tool_call_id = "call_client_searched_deploy"
        bridged = bridge_client_tool_search(
            [
                {"type": "tool_search_call", "call_id": "s1", "execution": "client", "arguments": {"query": "deploy"}},
                {
                    "type": "tool_search_output",
                    "call_id": "s1",
                    "status": "completed",
                    "execution": "client",
                    "tools": [{"type": "function", "name": "deploy", "parameters": {"type": "object"}}],
                },
            ],
            [
                {"type": "tool_search", "execution": "client"},
                {"type": "function", "name": "deploy", "defer_loading": True, "parameters": {"type": "object"}},
            ],
        )
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="bedrock/invoke/anthropic.claude-opus-5",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id=tool_call_id, type="function", function=Function(name="deploy", arguments="{}")
                            )
                        ],
                    ),
                )
            ],
        )

        try:
            responses_api_response = (
                LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                    request_input=bridged.input,
                    responses_api_request={"tools": list(bridged.tools)},
                    chat_completion_response=chat_completion_response,
                )
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        tool_calls = [item for item in responses_api_response.output if item.type == "function_call"]
        assert [(c.name, c.namespace) for c in tool_calls] == [("deploy", "deploy")]

    def test_transform_chat_completion_response_plain_tool_call_has_no_namespace(self):
        """A non-namespace function call must not gain a namespace attribute, matching
        the streaming path which only sets it when a namespace was restored."""
        tool_call_id = "call_plain_no_namespace"
        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gpt-4o",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id=tool_call_id,
                                type="function",
                                function=Function(
                                    name="get_weather",
                                    arguments='{"city":"Paris"}',
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        try:
            responses_api_response = (
                LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                    request_input="What is the weather in Paris?",
                    responses_api_request={
                        "tools": [
                            {
                                "type": "function",
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {}},
                            }
                        ]
                    },
                    chat_completion_response=chat_completion_response,
                )
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        tool_calls = [item for item in responses_api_response.output if item.type == "function_call"]
        assert len(tool_calls) == 1
        assert tool_calls[0].name == "get_weather"
        assert tool_calls[0].namespace is None
        assert "namespace" not in tool_calls[0].model_fields_set

    def test_transform_top_level_function_collision_stays_unnamespaced(self):
        tool_call_id = "call_top_level_collision"
        chat_completion_response = ModelResponse(
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id=tool_call_id,
                                type="function",
                                function=Function(name="run", arguments="{}"),
                            )
                        ],
                    ),
                )
            ]
        )
        responses_api_request = {
            "tools": [
                {"type": "function", "name": "run", "parameters": {"type": "object"}},
                {
                    "type": "namespace",
                    "name": "admin",
                    "tools": [
                        {
                            "type": "function",
                            "name": "run",
                            "parameters": {"type": "object"},
                        }
                    ],
                },
            ]
        }

        try:
            response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Run the tool",
                responses_api_request=responses_api_request,
                chat_completion_response=chat_completion_response,
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        tool_call = next(item for item in response.output if item.type == "function_call")
        assert tool_call.name == "run"
        assert getattr(tool_call, "namespace", None) is None


class TestFunctionCallTransformation:
    """Test cases for function_call input transformation"""

    def test_function_call_detection(self):
        """Test that function_call items are correctly detected"""
        function_call_item = {
            "type": "function_call",
            "name": "get_weather",
            "arguments": '{"location": "test"}',
            "call_id": "test_id",
        }

        function_call_output_item = {
            "type": "function_call_output",
            "call_id": "test_id",
            "output": "result",
        }

        regular_message = {"type": "message", "role": "user", "content": "Hello"}

        # Test function_call detection
        assert LiteLLMCompletionResponsesConfig._is_input_item_function_call(function_call_item)
        assert not LiteLLMCompletionResponsesConfig._is_input_item_function_call(function_call_output_item)
        assert not LiteLLMCompletionResponsesConfig._is_input_item_function_call(regular_message)

        # Test function_call_output detection (should still work)
        assert LiteLLMCompletionResponsesConfig._is_input_item_tool_call_output(function_call_output_item)
        assert not LiteLLMCompletionResponsesConfig._is_input_item_tool_call_output(function_call_item)
        assert not LiteLLMCompletionResponsesConfig._is_input_item_tool_call_output(regular_message)

    def test_function_call_transformation(self):
        """Test that function_call items are correctly transformed to assistant messages with tool calls"""
        function_call_item = {
            "type": "function_call",
            "name": "get_weather",
            "arguments": '{"location": "São Paulo, Brazil"}',
            "call_id": "call_123",
            "id": "call_123",
            "status": "completed",
        }

        result = LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
            function_call=function_call_item
        )

        assert len(result) == 1
        message = result[0]

        # Should be an assistant message
        assert message.get("role") == "assistant"
        assert message.get("content") is None  # Function calls don't have content

        # Should have tool calls
        tool_calls = message.get("tool_calls", [])
        assert len(tool_calls) == 1

        tool_call = tool_calls[0]
        assert tool_call.get("id") == "call_123"
        assert tool_call.get("type") == "function"

        function = tool_call.get("function", {})
        assert function.get("name") == "get_weather"
        assert function.get("arguments") == '{"location": "São Paulo, Brazil"}'

    def test_function_call_transformation_normalizes_redacted_arguments(self):
        """Redacted rows hold the bare sentinel in arguments, which is invalid JSON."""
        result = LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
            function_call={
                "type": "function_call",
                "name": "get_weather",
                "arguments": "redacted-by-litellm",
                "call_id": "call_123",
            }
        )

        assert result[0]["tool_calls"][0]["function"]["arguments"] == "{}"

    def test_function_call_transformation_json_encodes_object_arguments(self):
        """A decoded arguments object must be JSON-encoded, not str()'d.

        Clients and providers sometimes send `arguments` as an object rather
        than a JSON string; `str()` on a dict produces a Python repr with
        single quotes, which downstream JSON parsers reject with errors like
        "Expecting ',' delimiter".
        """
        function_call_item = {
            "type": "function_call",
            "name": "shell",
            "arguments": {"command": "ls", "timeout": 30, "flags": ["-l", "-a"]},
            "call_id": "call_123",
            "id": "call_123",
            "status": "completed",
        }

        result = LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
            function_call=function_call_item
        )

        arguments = result[0].get("tool_calls", [])[0].get("function", {}).get("arguments")
        assert json.loads(arguments) == {"command": "ls", "timeout": 30, "flags": ["-l", "-a"]}
        assert "'" not in arguments

    def test_create_tool_call_chunk_json_encodes_object_arguments(self):
        """Cached tool_call definitions with object arguments stay valid JSON."""
        chunk = LiteLLMCompletionResponsesConfig._create_tool_call_chunk(
            tool_use_definition={
                "id": "call_456",
                "type": "function",
                "function": {"name": "shell", "arguments": {"command": "ls"}},
            },
            tool_call_id="call_456",
        )

        assert json.loads(chunk["function"]["arguments"]) == {"command": "ls"}

    def test_create_tool_call_chunk_keeps_empty_arguments_default(self):
        """Missing arguments still fall back to an empty JSON object."""
        chunk = LiteLLMCompletionResponsesConfig._create_tool_call_chunk(
            tool_use_definition={"id": "call_789", "type": "function", "function": {"name": "shell"}},
            tool_call_id="call_789",
        )

        assert chunk == {
            "id": "call_789",
            "type": "function",
            "function": {"name": "shell", "arguments": "{}"},
        }

    def test_replayed_function_call_tool_calls_omit_streaming_index_field(self) -> None:
        """Outbound chat assistant tool_calls from Responses function_call items must not include streaming index."""
        chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="openai/gpt-4o",
            input=[
                {
                    "type": "function_call",
                    "call_id": "call_123",
                    "name": "shell",
                    "arguments": '{"command": "pytest"}',
                }
            ],
            responses_api_request={},
        )
        assert chat_request["messages"] == [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "shell", "arguments": '{"command": "pytest"}'},
                    }
                ],
            }
        ]

    @pytest.mark.parametrize(
        ("tool_call_item", "expected_arguments"),
        [
            ({"type": "function_call", "name": "list_files", "arguments": "", "call_id": "call_1"}, {}),
            ({"type": "function_call", "name": "list_files", "call_id": "call_1"}, {}),
            ({"type": "custom_tool_call", "name": "apply_patch", "input": "", "call_id": "call_1"}, {"content": ""}),
            ({"type": "custom_tool_call", "name": "apply_patch", "call_id": "call_1"}, {"content": ""}),
        ],
    )
    def test_replayed_tool_call_without_arguments_is_sent_as_valid_json(
        self, tool_call_item: dict[str, str], expected_arguments: dict[str, str]
    ):
        """Strict Chat Completions gateways reject an assistant tool call whose arguments are not JSON."""
        output_type: Final = (
            "custom_tool_call_output" if tool_call_item["type"] == "custom_tool_call" else "function_call_output"
        )
        messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=[
                {"type": "message", "role": "user", "content": "List the files"},
                tool_call_item,
                {"type": output_type, "call_id": "call_1", "output": "a.txt"},
            ],
            responses_api_request={},
        )

        tool_calls: Final = list(
            chain.from_iterable(message_field(message, "tool_calls") or [] for message in messages)
        )
        assert [json.loads(tool_call["function"]["arguments"]) for tool_call in tool_calls] == [expected_arguments]

    def test_tool_call_without_arguments_is_returned_as_an_empty_json_object(self):
        """Responses API clients parse a function_call item's arguments as JSON."""
        from litellm.types.utils import Choices, Message, ModelResponse

        tool_call_id: Final = "call_returned_without_arguments"
        try:
            items: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
                chat_completion_response=ModelResponse(
                    choices=[
                        Choices(
                            message=Message(
                                content=None,
                                tool_calls=[
                                    {
                                        "id": tool_call_id,
                                        "type": "function",
                                        "function": {"name": "list_files", "arguments": ""},
                                    }
                                ],
                            )
                        )
                    ]
                ),
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        assert [json.loads(item.arguments) for item in items] == [{}]

    def test_cached_custom_tool_call_without_input_keeps_its_content_wrapper(self):
        """A custom tool call the model made with no input is replayed from the cache on the next turn."""
        tool_call_id: Final = "call_cached_custom_without_input"
        TOOL_CALLS_CACHE.set_cache(
            key=tool_call_id,
            value={"id": tool_call_id, "type": "function", "function": {"name": "apply_patch", "arguments": ""}},
        )

        try:
            messages: Final = (
                LiteLLMCompletionResponsesConfig._transform_responses_api_tool_call_output_to_chat_completion_message(
                    tool_call_output={"type": "custom_tool_call_output", "call_id": tool_call_id, "output": "ok"}
                )
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        assert json.loads(messages[0]["tool_calls"][0]["function"]["arguments"]) == {"content": ""}

    def test_cached_tool_call_without_arguments_is_sent_as_valid_json(self):
        """A tool call the model made with no arguments is replayed from the cache on the next turn."""
        tool_call_id: Final = "call_cached_without_arguments"
        TOOL_CALLS_CACHE.set_cache(
            key=tool_call_id,
            value={"id": tool_call_id, "type": "function", "function": {"name": "list_files", "arguments": ""}},
        )

        try:
            messages: Final = (
                LiteLLMCompletionResponsesConfig._transform_responses_api_tool_call_output_to_chat_completion_message(
                    tool_call_output={"type": "function_call_output", "call_id": tool_call_id, "output": "a.txt"}
                )
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        assert json.loads(messages[0]["tool_calls"][0]["function"]["arguments"]) == {}

    def test_complete_input_transformation_with_function_calls(self):
        """Test the complete transformation with the exact input from the issue"""
        test_input = [
            {
                "type": "message",
                "role": "user",
                "content": "How is the weather in São Paulo today ?",
            },
            {
                "type": "function_call",
                "arguments": '{"location": "São Paulo, Brazil"}',
                "call_id": "call_1fe70e2a-a596-45ef-b72c-9b8567c460e5",
                "name": "get_weather",
                "id": "call_1fe70e2a-a596-45ef-b72c-9b8567c460e5",
                "status": "completed",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1fe70e2a-a596-45ef-b72c-9b8567c460e5",
                "output": "Rainy",
            },
        ]

        # This should not raise an error (previously would raise "Invalid content type: <class 'NoneType'>")
        messages = LiteLLMCompletionResponsesConfig._transform_response_input_param_to_chat_completion_message(
            input=test_input
        )

        assert len(messages) == 3

        # First message: user message
        user_msg = messages[0]
        assert user_msg.get("role") == "user"
        assert user_msg.get("content") == "How is the weather in São Paulo today ?"

        # Second message: assistant message with tool call
        assistant_msg = messages[1]
        assert assistant_msg.get("role") == "assistant"
        assert assistant_msg.get("tool_calls") is not None
        assert len(assistant_msg.get("tool_calls", [])) == 1

        tool_call = assistant_msg.get("tool_calls")[0]
        assert tool_call.get("function", {}).get("name") == "get_weather"

        # Third message: tool output
        tool_msg = messages[2]
        assert tool_msg.get("role") == "tool"
        assert tool_msg.get("content") == "Rainy"
        assert tool_msg.get("tool_call_id") == "call_1fe70e2a-a596-45ef-b72c-9b8567c460e5"

    def test_complete_request_transformation_with_function_calls(self):
        """Test the complete request transformation that would be used by the responses API"""
        test_input = [
            {
                "type": "message",
                "role": "user",
                "content": "How is the weather in São Paulo today ?",
            },
            {
                "type": "function_call",
                "arguments": '{"location": "São Paulo, Brazil"}',
                "call_id": "call_1fe70e2a-a596-45ef-b72c-9b8567c460e5",
                "name": "get_weather",
                "id": "call_1fe70e2a-a596-45ef-b72c-9b8567c460e5",
                "status": "completed",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1fe70e2a-a596-45ef-b72c-9b8567c460e5",
                "output": "Rainy",
            },
        ]

        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get current temperature for a given location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City and country e.g. Bogotá, Colombia",
                        }
                    },
                    "required": ["location"],
                    "additionalProperties": False,
                },
            }
        ]

        responses_api_request = {"store": False, "tools": tools}

        # This should work without errors for non-OpenAI models
        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="gemini/gemini-2.0-flash",
            input=test_input,
            responses_api_request=responses_api_request,
            extra_headers={"X-Test-Header": "test-value"},
        )

        assert "messages" in result
        assert "model" in result
        assert "tools" in result

        messages = result["messages"]
        assert len(messages) == 3
        assert result["model"] == "gemini/gemini-2.0-flash"

        # Verify the structure is correct for chat completion
        user_msg = messages[0]
        assert user_msg["role"] == "user"

        assistant_msg = messages[1]
        assert assistant_msg["role"] == "assistant"
        assert "tool_calls" in assistant_msg

        tool_msg = messages[2]
        assert tool_msg["role"] == "tool"

        assert result["extra_headers"] == {"X-Test-Header": "test-value"}

    def test_drops_tool_choice_when_no_tools(self):
        """Chat completions providers reject tool_choice when no tools are present."""
        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="azure_ai/grok-4.3",
            input="who are you?",
            responses_api_request={"tool_choice": "auto", "tools": []},
            custom_llm_provider="azure_ai",
        )

        assert "tool_choice" not in result
        assert "tools" not in result

    def test_safety_identifier_forwarded_to_chat_completion_request(self) -> None:
        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="bedrock/global.openai.gpt-5.6-luna",
            input="hi",
            responses_api_request={"safety_identifier": "user-7f3a"},
            custom_llm_provider="bedrock",
        )

        assert result["safety_identifier"] == "user-7f3a"

    def test_parallel_tool_calls_dropped_when_no_chat_tools_remain(self) -> None:
        transform: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request
        hosted_tool_search: Final = {"type": "tool_search", "execution": "server"}
        function_tool: Final = {
            "type": "function",
            "name": "get_goal",
            "description": "Returns the current goal.",
            "parameters": {"type": "object", "properties": {}},
            "strict": True,
        }

        empty_tools_result: Final = transform(
            model="azure/gpt-5.4-mini",
            input="Reply with just the word pong.",
            responses_api_request={"tools": [], "parallel_tool_calls": True},
            custom_llm_provider="azure",
        )
        hosted_only_result: Final = transform(
            model="azure/gpt-5.4-mini",
            input="Reply with just the word pong.",
            responses_api_request={"tools": [hosted_tool_search], "parallel_tool_calls": True},
            custom_llm_provider="azure",
        )
        function_tools_result: Final = transform(
            model="azure/gpt-5.4-mini",
            input="Reply with just the word pong.",
            responses_api_request={"tools": [function_tool], "parallel_tool_calls": True},
            custom_llm_provider="azure",
        )

        assert "parallel_tool_calls" not in empty_tools_result
        assert "parallel_tool_calls" not in hosted_only_result
        assert function_tools_result["parallel_tool_calls"] is True

    def test_function_call_without_call_id_fallback_to_id(self):
        """Test that function_call items can use 'id' field when 'call_id' is missing"""
        function_call_item = {
            "type": "function_call",
            "name": "get_weather",
            "arguments": '{"location": "test"}',
            "id": "fallback_id",  # Only has 'id', not 'call_id'
        }

        result = LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
            function_call=function_call_item
        )

        assert len(result) == 1
        message = result[0]
        tool_calls = message.get("tool_calls", [])
        assert len(tool_calls) == 1

        tool_call = tool_calls[0]
        assert tool_call.get("id") == "fallback_id"

    def test_ensure_tool_results_preserves_cached_openai_object_tool_call(self):
        """
        Test cached ChatCompletionMessageToolCall objects are normalized correctly.
        """
        tool_call_id = "call_cached_openai_object"
        TOOL_CALLS_CACHE.set_cache(
            key=tool_call_id,
            value=ChatCompletionMessageToolCall(
                id=tool_call_id,
                type="function",
                function=Function(
                    name="search_web",
                    arguments='{"query": "python bugs"}',
                ),
            ),
        )

        messages_missing_tool_calls = [
            {"role": "user", "content": "Search for python bugs"},
            {"role": "assistant", "content": None, "tool_calls": []},
            {
                "role": "tool",
                "content": "Found 5 results",
                "tool_call_id": tool_call_id,
            },
        ]

        try:
            fixed_messages = LiteLLMCompletionResponsesConfig._ensure_tool_results_have_corresponding_tool_calls(
                messages=messages_missing_tool_calls,
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        assistant_msg = fixed_messages[1]
        tool_calls = assistant_msg.get("tool_calls", [])
        assert len(tool_calls) == 1

        tool_call = tool_calls[0]
        function = tool_call.get("function", {})
        assert function.get("name") == "search_web"
        assert function.get("arguments") == '{"query": "python bugs"}'

    def test_ensure_tool_results_preserves_cached_attr_object_tool_call(self):
        """
        Test cached attribute-only tool call objects are normalized correctly.
        """

        class AttrOnlyFunction:
            def __init__(self, name: str, arguments: str):
                self.name = name
                self.arguments = arguments

        class AttrOnlyToolCall:
            def __init__(self, id: str, type: str, function: AttrOnlyFunction):
                self.id = id
                self.type = type
                self.function = function

        tool_call_id = "call_cached_attr_object"
        TOOL_CALLS_CACHE.set_cache(
            key=tool_call_id,
            value=AttrOnlyToolCall(
                id=tool_call_id,
                type="function",
                function=AttrOnlyFunction(
                    name="search_web",
                    arguments='{"query": "attribute objects"}',
                ),
            ),
        )

        messages_missing_tool_calls = [
            {"role": "user", "content": "Search using attr object"},
            {"role": "assistant", "content": None, "tool_calls": []},
            {
                "role": "tool",
                "content": "Found 3 results",
                "tool_call_id": tool_call_id,
            },
        ]

        try:
            fixed_messages = LiteLLMCompletionResponsesConfig._ensure_tool_results_have_corresponding_tool_calls(
                messages=messages_missing_tool_calls,
            )
        finally:
            TOOL_CALLS_CACHE.delete_cache(key=tool_call_id)

        assistant_msg = fixed_messages[1]
        tool_calls = assistant_msg.get("tool_calls", [])
        assert len(tool_calls) == 1

        tool_call = tool_calls[0]
        function = tool_call.get("function", {})
        assert function.get("name") == "search_web"
        assert function.get("arguments") == '{"query": "attribute objects"}'


class TestToolChoiceTransformation:
    """Test the tool_choice transformation fix for Cursor IDE bug"""

    def test_transform_tool_choice_cursor_bug_fix(self):
        """
        Test that {"type": "tool"} is transformed to "required".
        This fixes the Anthropic error: "tool_choice.tool.name: Field required"
        """
        result = LiteLLMCompletionResponsesConfig._transform_tool_choice({"type": "tool"})
        assert result == "required"

    def test_transform_tool_choice_preserves_function_with_name(self):
        """Test that valid OpenAI format with function name passes through unchanged"""
        tool_choice = {"type": "function", "function": {"name": "my_tool"}}
        result = LiteLLMCompletionResponsesConfig._transform_tool_choice(tool_choice)
        assert result == tool_choice

    def test_transform_tool_choice_responses_flat_function_name(self):
        """Responses-API forced-function with a top-level name maps to the nested Chat
        Completions shape instead of degrading to required and dropping the name"""
        result = LiteLLMCompletionResponsesConfig._transform_tool_choice({"type": "function", "name": "get_weather"})
        assert result == {"type": "function", "function": {"name": "get_weather"}}

    def test_transform_tool_choice_custom_follows_function_downgrade(self):
        """
        This bridge downgrades custom tools to function tools
        (convert_custom_tool_to_function_tool), so a custom tool_choice must become a
        function tool_choice naming the same tool or it references a tool type absent
        from the converted request.
        """
        flat = LiteLLMCompletionResponsesConfig._transform_tool_choice({"type": "custom", "name": "ApplyPatch"})
        assert flat == {"type": "function", "function": {"name": "ApplyPatch"}}

        nested = LiteLLMCompletionResponsesConfig._transform_tool_choice(
            {"type": "custom", "custom": {"name": "ApplyPatch"}}
        )
        assert nested == {"type": "function", "function": {"name": "ApplyPatch"}}

    def test_transform_tool_choice_custom_without_name_falls_back_to_required(self):
        result = LiteLLMCompletionResponsesConfig._transform_tool_choice({"type": "custom"})
        assert result == "required"

    def test_transform_tool_choice_function_without_name_falls_back_to_required(self):
        """A function-type dict with no name still falls back to required"""
        result = LiteLLMCompletionResponsesConfig._transform_tool_choice({"type": "function"})
        assert result == "required"

    def test_transform_tool_choice_function_empty_name_falls_back_to_required(self):
        """An empty top-level name is falsy and must not produce an empty function name"""
        result = LiteLLMCompletionResponsesConfig._transform_tool_choice({"type": "function", "name": ""})
        assert result == "required"

    @pytest.mark.parametrize(
        "request_tool_choice,expected",
        [
            ({"type": "function", "name": "run_command"}, {"type": "function", "name": "run_command"}),
            ({"type": "function", "function": {"name": "run_command"}}, {"type": "function", "name": "run_command"}),
            ({"type": "custom", "name": "ApplyPatch"}, {"type": "custom", "name": "ApplyPatch"}),
            ({"type": "custom", "custom": {"name": "ApplyPatch"}}, {"type": "custom", "name": "ApplyPatch"}),
            ({"type": "function"}, "required"),
            ({"type": "tool"}, "required"),
            ({"type": "auto"}, "auto"),
            ("required", "required"),
            ("none", "none"),
            (None, "auto"),
            ("any", "auto"),
            ("run_command", "auto"),
            ({"name": "run_command"}, "auto"),
            (
                {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "run_command"}]},
                {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "run_command"}]},
            ),
        ],
    )
    def test_transform_tool_choice_for_responses_api_response(
        self, request_tool_choice: object, expected: str | dict[str, object]
    ) -> None:
        result: Final = LiteLLMCompletionResponsesConfig.transform_tool_choice_for_responses_api_response(
            request_tool_choice
        )
        assert result == expected

    def test_non_streamed_response_echoes_named_tool_choice_in_responses_api_shape(self) -> None:
        chat_completion_response: Final = ModelResponse(
            id="chatcmpl-named-tool-choice",
            created=1748575031,
            model="claude-haiku-4-5",
            object="chat.completion",
            choices=[
                Choices(
                    index=0,
                    finish_reason="tool_calls",
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_pwd",
                                type="function",
                                function=Function(name="run_command", arguments='{"command":"pwd"}'),
                            )
                        ],
                    ),
                )
            ],
        )

        responses_api_response: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Run the command pwd.",
                responses_api_request={"tool_choice": {"type": "function", "name": "run_command"}},
                chat_completion_response=chat_completion_response,
            )
        )

        assert responses_api_response.tool_choice == {"type": "function", "name": "run_command"}

    def test_non_streamed_response_with_unrecognized_tool_choice_echoes_auto(self) -> None:
        chat_completion_response: Final = ModelResponse(
            id="chatcmpl-unrecognized-tool-choice",
            created=1748575031,
            model="claude-haiku-4-5",
            object="chat.completion",
            choices=[
                Choices(
                    index=0,
                    finish_reason="stop",
                    message=Message(role="assistant", content="/Users/dev"),
                )
            ],
        )

        responses_api_response: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="Run the command pwd.",
                responses_api_request={"tool_choice": "any"},
                chat_completion_response=chat_completion_response,
            )
        )

        assert responses_api_response.tool_choice == "auto"


class TestContentTypeTransformation:
    """Test content type transformation from Responses API to Chat Completion format"""

    def test_tool_result_content_type_transformed_to_text(self):
        """
        Test that 'tool_result' content type is transformed to 'text'.
        This fixes: Invalid user message - content type 'tool_result' not valid.
        """
        result = LiteLLMCompletionResponsesConfig._get_chat_completion_request_content_type("tool_result")
        assert result == "text"

    def test_input_text_content_type_transformed_to_text(self):
        """Test that 'input_text' content type is transformed to 'text'"""
        result = LiteLLMCompletionResponsesConfig._get_chat_completion_request_content_type("input_text")
        assert result == "text"

    def test_none_text_blocks_filtered_out(self):
        """
        Test that content blocks with None text are filtered out.
        This fixes: TypeError: object of type 'NoneType' has no len()
        in Anthropic transformation when text is None.
        """
        content = [
            {"type": "text", "text": "valid text"},
            {"type": "text", "text": None},  # Should be filtered out
            {"type": "text", "text": "another valid"},
        ]
        result = LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(content)
        assert len(result) == 2
        assert result[0]["text"] == "valid text"
        assert result[1]["text"] == "another valid"

    def test_encrypted_content_blocks_preserved_as_text(self):
        """
        OpenAI Responses agent messages can include encrypted_content blocks.
        Chat-completions providers need the payload as text instead of silently
        dropping it.
        """
        content = [
            {"type": "input_text", "text": "Payload:\n"},
            {
                "type": "encrypted_content",
                "encrypted_content": "Reply exactly INPUT_AGENT_OK",
            },
        ]

        result = LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(content)

        assert result == [
            {"type": "text", "text": "Payload:\n"},
            {"type": "text", "text": "Reply exactly INPUT_AGENT_OK"},
        ]


def _deferred_tools_with_server_tool_search() -> list[dict[str, object]]:
    return [
        {"type": "tool_search", "execution": "server"},
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            "defer_loading": True,
        },
        {
            "type": "namespace",
            "name": "finance",
            "tools": [
                {
                    "type": "function",
                    "name": "get_stock_price",
                    "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}},
                    "defer_loading": True,
                }
            ],
        },
    ]


def _chat_response_with_tool_search_call(
    search_arguments: str, search_call_id: str = "srvtoolu_01Search"
) -> ModelResponse:
    return ModelResponse(
        id="chatcmpl-tool-search",
        created=1748575031,
        model="claude-sonnet-5-5",
        object="chat.completion",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": search_call_id,
                            "type": "function",
                            "function": {"name": "tool_search_tool_regex", "arguments": search_arguments},
                        },
                        {
                            "id": "toolu_01Weather",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        },
                    ],
                },
            }
        ],
    )


_STOCK_PRICE_TOOL: Final = {"type": "function", "name": "get_stock_price", "defer_loading": True}
_FX_RATE_TOOL: Final = {"type": "function", "name": "get_fx_rate", "defer_loading": True}
_CONVERT_TOOL: Final = {"type": "custom", "name": "convert_currency", "defer_loading": True}
_FINANCE_NAMESPACE: Final = {
    "type": "namespace",
    "name": "finance",
    "description": "Market data",
    "tools": [_STOCK_PRICE_TOOL, _FX_RATE_TOOL, _CONVERT_TOOL, {"type": "web_search"}],
}
_UNNAMED_TOOL: Final = {"type": "function", "name": None}


def _chat_response_with_tool_search_result(result_content: Mapping[str, object]) -> ModelResponse:
    response: Final = _chat_response_with_tool_search_call('{"pattern": "weather"}')
    message: Final = response.choices[0].message
    return response.model_copy(
        update={
            "choices": [
                response.choices[0].model_copy(
                    update={
                        "message": Message(
                            content=None,
                            tool_calls=message.tool_calls,
                            provider_specific_fields={
                                "tool_results": [
                                    {
                                        "type": "tool_search_tool_result",
                                        "tool_use_id": "srvtoolu_01Search",
                                        "content": result_content,
                                    }
                                ]
                            },
                        )
                    }
                )
            ]
        }
    )


def _stateless_tool_search_input(
    call_id: str | None, output_status: Literal["completed", "incomplete"]
) -> Sequence[Mapping[str, object]]:
    return [
        {"type": "message", "role": "user", "content": "What is the weather in Paris right now?"},
        {
            "type": "tool_search_call",
            "id": "tsc_01",
            "call_id": call_id,
            "arguments": {"pattern": "weather"},
            "execution": "server",
            "status": "completed",
        },
        {
            "type": "tool_search_output",
            "id": "tso_01",
            "call_id": call_id,
            "execution": "server",
            "status": output_status,
            "tools": [_deferred_tools_with_server_tool_search()[1]],
        },
        {
            "type": "function_call",
            "call_id": "toolu_01Weather",
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
        },
        {"type": "function_call_output", "call_id": "toolu_01Weather", "output": "18C and sunny"},
    ]


class TestToolTransformation:
    """Test cases for tool transformation from Responses API to Chat Completion format"""

    def test_transform_vertex_ai_tools(self):
        """Test that Vertex AI tools are passed through as-is"""
        from litellm.types.llms.vertex_ai import VertexToolName

        # Create a Vertex AI tool using the enum value
        vertex_tool = {VertexToolName.CODE_EXECUTION.value: {}}

        tools = [vertex_tool]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        assert result_tools[0] == vertex_tool
        assert web_search_options is None

    def test_transform_mcp_tools(self):
        """Test that MCP tools are passed through as-is"""
        mcp_tool = {
            "type": "mcp",
            "server_label": "zapier",
            "server_url": "https://mcp.zapier.com/api/mcp/mcp",
            "headers": {"Authorization": "Bearer token123"},
        }

        tools = [mcp_tool]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        assert result_tools[0] == mcp_tool
        assert result_tools[0]["type"] == "mcp"
        assert web_search_options is None

    def test_transform_computer_use_tools(self):
        """Test that computer_use tools are dropped (no Chat Completions equivalent).

        This deliberately reverses the previous pass-through regression guard:
        forwarding computer_use verbatim made Chat Completions providers reject
        the whole request with "'function' is a required property", so the
        bridge now drops such tools (with a warning log) instead.
        """
        computer_use_tool = {
            "type": "computer_use",
            "display_width_px": 1024,
            "display_height_px": 768,
        }

        tools = [computer_use_tool]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert - computer_use has no Chat Completions equivalent, so it is dropped
        assert len(result_tools) == 0
        assert web_search_options is None

    def test_transform_codex_tools_offers_client_tool_search_as_a_function(self) -> None:
        codex_tools: Final = [
            {
                "type": "function",
                "name": "exec_command",
                "description": "Runs a command in a PTY.",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
                "strict": True,
            },
            {
                "type": "function",
                "name": "write_stdin",
                "description": "Writes characters to an existing session's stdin.",
                "parameters": {
                    "type": "object",
                    "properties": {"session_id": {"type": "number"}, "chars": {"type": "string"}},
                    "required": ["session_id", "chars"],
                },
                "strict": True,
            },
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "The `apply_patch` tool can be used to edit files.",
                "format": {
                    "type": "grammar",
                    "syntax": "lark",
                    "definition": 'start: begin_patch hunk+ end_patch\nbegin_patch: "*** Begin Patch" LF\n',
                },
            },
            {
                "type": "tool_search",
                "execution": "client",
                "description": (
                    "# Tool discovery\n\nSearches over deferred tool metadata with BM25 and exposes matching tools "
                    "for the next model call.\n\nYou have access to tools from the following sources:\n"
                    "- Multi-agent tools: Spawn and manage sub-agents.\nSome of the tools may not have been provided "
                    "to you upfront, and you should use this tool (`tool_search`) to search for the required tools. "
                    "For MCP tool discovery, always use `tool_search` instead of `list_mcp_resources` or "
                    "`list_mcp_resource_templates`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "number", "description": "Maximum number of tools to return. Defaults to 8."},
                        "query": {"type": "string", "description": "Search query for deferred tools."},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {"type": "web_search", "external_web_access": False, "search_content_types": ["text", "image"]},
        ]
        codex_search: Final = codex_tools[3]

        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=codex_tools)

        assert all(tool.get("type") == "function" for tool in result_tools)
        assert [tool["function"]["name"] for tool in result_tools] == [
            "exec_command",
            "write_stdin",
            "apply_patch",
            "tool_search",
        ]
        assert result_tools[3]["function"]["description"] == codex_search["description"]
        assert result_tools[3]["function"]["parameters"] == codex_search["parameters"]
        assert web_search_options is not None

    @pytest.mark.parametrize("provider", ["anthropic", "azure_ai"])
    def test_server_tool_search_becomes_anthropic_tool_search_for_claude(self, provider: str) -> None:
        transform: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request
        result: Final = transform(
            model=f"{provider}/claude-sonnet-5-5",
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
            custom_llm_provider=provider,
        )

        chat_tools: Final = result["tools"]
        assert chat_tools[0] == {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
        assert [tool["function"]["name"] for tool in chat_tools[1:]] == ["get_weather", "finance__get_stock_price"]
        assert [tool["defer_loading"] for tool in chat_tools[1:]] == [True, True]

    def test_server_tool_search_dropped_for_models_without_tool_search(self) -> None:
        model: Final = "openai/model-with-no-cost-map-entry"
        assert litellm.supports_tool_search(model) is False

        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
            custom_llm_provider="openai",
        )

        assert [tool["type"] for tool in result["tools"]] == ["function", "function"]

    def test_dropping_the_search_tool_undefers_the_remaining_tools(self) -> None:
        model: Final = "azure_ai/claude-opus-4-1"
        assert litellm.supports_tool_search(model, "azure_ai") is False

        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
            custom_llm_provider="azure_ai",
        )

        assert [tool["type"] for tool in result["tools"]] == ["function", "function"]
        assert all("defer_loading" not in tool for tool in result["tools"])

    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            ("anthropic/claude-sonnet-5-5", "anthropic"),
            ("vertex_ai/claude-sonnet-5-5", "vertex_ai"),
            ("bedrock/invoke/us.anthropic.claude-sonnet-5-5-v1:0", "bedrock"),
            ("azure_ai/claude-sonnet-5-5", "azure_ai"),
        ],
    )
    def test_claude_routes_keep_the_callers_deferral_when_no_server_search_tool_is_sent(
        self, model: str, provider: str
    ) -> None:
        function_tools: Final = [
            tool for tool in _deferred_tools_with_server_tool_search() if tool["type"] != "tool_search"
        ]

        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": function_tools},
            custom_llm_provider=provider,
        )

        assert [tool["function"]["name"] for tool in result["tools"]] == ["get_weather", "finance__get_stock_price"]
        assert [tool["defer_loading"] for tool in result["tools"]] == [True, True]

    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            ("mistral/mistral-large-latest", "mistral"),
            ("gemini/gemini-2.5-flash", "gemini"),
            ("bedrock/converse/us.anthropic.claude-sonnet-5-5-v1:0", "bedrock"),
        ],
    )
    def test_routes_without_anthropic_deferral_get_deferred_tools_undeferred(self, model: str, provider: str) -> None:
        tools: Final = [tool for tool in _deferred_tools_with_server_tool_search() if tool["type"] != "tool_search"]

        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": tools},
            custom_llm_provider=provider,
        )

        assert [tool["function"]["name"] for tool in result["tools"]] == ["get_weather", "finance__get_stock_price"]
        assert all("defer_loading" not in tool for tool in result["tools"])

    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            ("anthropic/claude-sonnet-5-5", "anthropic"),
            ("bedrock/invoke/us.anthropic.claude-opus-5", "bedrock"),
            ("gemini/gemini-2.5-flash", "gemini"),
        ],
    )
    def test_tools_loaded_by_a_client_side_search_go_out_undeferred(self, model: str, provider: str) -> None:
        tools: Final = [
            {"type": "tool_search", "execution": "client"},
            {"type": "function", "name": "deploy", "defer_loading": True, "parameters": {"type": "object"}},
        ]

        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="Deploy the service.",
            responses_api_request={"tools": tools},
            custom_llm_provider=provider,
        )

        assert [tool["function"]["name"] for tool in result["tools"]] == ["tool_search", "deploy"]
        assert all("defer_loading" not in tool for tool in result["tools"])

    def test_native_bm25_search_tool_keeps_the_other_tools_deferred(self) -> None:
        tools: Final = [
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
            *_deferred_tools_with_server_tool_search()[1:],
        ]

        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic/claude-sonnet-5-5",
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": tools},
            custom_llm_provider="anthropic",
        )

        chat_tools: Final = result["tools"]
        assert chat_tools[0] == {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
        assert [tool["defer_loading"] for tool in chat_tools[1:]] == [True, True]

    @pytest.mark.parametrize(
        "native_search_tool",
        [
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
        ],
    )
    def test_server_tool_search_beside_a_native_search_tool_sends_only_the_native_one(
        self, native_search_tool: Mapping[str, str]
    ) -> None:
        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic/claude-sonnet-5-5",
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": [native_search_tool, *_deferred_tools_with_server_tool_search()]},
            custom_llm_provider="anthropic",
        )

        chat_tools: Final = result["tools"]
        assert [tool for tool in chat_tools if tool["type"] != "function"] == [native_search_tool]
        assert [tool["defer_loading"] for tool in chat_tools if tool["type"] == "function"] == [True, True]

    def test_native_search_tool_passes_through_routes_without_tool_search(self) -> None:
        model: Final = "azure_ai/claude-opus-4-1"
        assert litellm.supports_tool_search(model, "azure_ai") is False
        tools: Final = [
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
            *_deferred_tools_with_server_tool_search()[1:],
        ]

        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": tools},
            custom_llm_provider="azure_ai",
        )

        chat_tools: Final = result["tools"]
        assert chat_tools[0] == {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
        assert [tool["defer_loading"] for tool in chat_tools[1:]] == [True, True]

    def test_server_tool_search_follows_the_bedrock_route(self) -> None:
        transform: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request
        converse: Final = transform(
            model="bedrock/anthropic.claude-sonnet-5-5",
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
            custom_llm_provider="bedrock",
        )
        invoke: Final = transform(
            model="bedrock/invoke/anthropic.claude-sonnet-5-5",
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
            custom_llm_provider="bedrock",
        )

        assert [tool["type"] for tool in converse["tools"]] == ["function", "function"]
        assert invoke["tools"][0] == {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}

    def test_caller_function_named_like_the_search_tool_stays_a_function_call(self) -> None:
        items: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
            chat_completion_response=_chat_response_with_tool_search_call(
                '{"pattern": "weather"}', search_call_id="call_01Mine"
            ),
            responses_api_request={
                "tools": [
                    *_deferred_tools_with_server_tool_search(),
                    {"type": "function", "name": "tool_search_tool_regex", "parameters": {"type": "object"}},
                ]
            },
        )

        assert [(item.type, item.name) for item in items] == [
            ("function_call", "tool_search_tool_regex"),
            ("function_call", "get_weather"),
        ]

    def test_defer_loading_must_be_a_boolean(self) -> None:
        transform: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools
        namespace_tool: Final = {
            "type": "namespace",
            "name": "finance",
            "tools": [{"type": "function", "name": "get_stock_price", "parameters": {"type": "object"}}],
        }

        with pytest.raises(litellm.BadRequestError, match="defer_loading must be a boolean"):
            transform(tools=[{**namespace_tool, "tools": [{**namespace_tool["tools"][0], "defer_loading": "false"}]}])
        with pytest.raises(litellm.BadRequestError, match="defer_loading must be a boolean"):
            transform(tools=[{"type": "function", "name": "get_weather", "parameters": {}, "defer_loading": "false"}])
        not_deferred, _ = transform(
            tools=[
                {**namespace_tool, "tools": [{**namespace_tool["tools"][0], "defer_loading": False}]},
                {"type": "function", "name": "get_weather", "parameters": {}, "defer_loading": False},
            ]
        )
        assert [tool["function"]["name"] for tool in not_deferred] == ["finance__get_stock_price", "get_weather"]
        assert all("defer_loading" not in tool for tool in not_deferred)

    @pytest.mark.parametrize("global_drop_params", [False, True])
    def test_malformed_tool_flags_answer_400_unless_drop_params_drops_them(
        self, monkeypatch: pytest.MonkeyPatch, global_drop_params: bool
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", global_drop_params)
        transform: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request
        tools: Final = [
            {"type": "tool_search", "execution": "server"},
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"},
                "defer_loading": "false",
                "allowed_callers": "direct",
            },
            {
                "type": "namespace",
                "name": "finance",
                "tools": [
                    "not a tool",
                    {
                        "type": "function",
                        "name": "get_stock_price",
                        "parameters": {"type": "object"},
                        "defer_loading": 1,
                        "allowed_callers": "direct",
                    },
                    {
                        "type": "function",
                        "name": "get_fx_rate",
                        "parameters": {"type": "object"},
                        "defer_loading": True,
                    },
                ],
            },
            {"type": "custom", "name": "apply_patch", "defer_loading": "yes"},
        ]

        if not global_drop_params:
            with pytest.raises(litellm.BadRequestError):
                transform(
                    model="anthropic/claude-sonnet-5-5",
                    input="What is the weather in Paris right now?",
                    responses_api_request={"tools": tools},
                    custom_llm_provider="anthropic",
                )
        result: Final = transform(
            model="anthropic/claude-sonnet-5-5",
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": tools},
            custom_llm_provider="anthropic",
            drop_params=None if global_drop_params else True,
        )

        function_tools: Final = [tool for tool in result["tools"] if tool["type"] == "function"]
        assert {tool["function"]["name"]: tool.get("defer_loading", False) for tool in function_tools} == {
            "get_weather": False,
            "finance__get_stock_price": False,
            "finance__get_fx_rate": True,
            "apply_patch": False,
        }
        assert all("allowed_callers" not in tool for tool in function_tools)

    @pytest.mark.parametrize("execution", ["", "bogus", 5, ["server"]])
    def test_malformed_tool_search_execution_answers_400_unless_drop_params_drops_it(self, execution: object) -> None:
        transform: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request
        tools: Final = [{"type": "tool_search", "execution": execution}, *_deferred_tools_with_server_tool_search()[1:]]

        with pytest.raises(litellm.BadRequestError, match="tool_search execution must be 'server' or 'client'"):
            transform(
                model="anthropic/claude-sonnet-5-5",
                input="What is the weather in Paris right now?",
                responses_api_request={"tools": tools},
                custom_llm_provider="anthropic",
            )
        dropped: Final = transform(
            model="anthropic/claude-sonnet-5-5",
            input="What is the weather in Paris right now?",
            responses_api_request={"tools": tools},
            custom_llm_provider="anthropic",
            drop_params=True,
        )
        items: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
            chat_completion_response=_chat_response_with_tool_search_call('{"pattern": "weather"}'),
            responses_api_request={"tools": tools},
        )

        assert dropped["tools"][0] == {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
        assert all(tool.get("defer_loading") is True for tool in dropped["tools"][1:])
        assert [item.type for item in items] == ["tool_search_call", "function_call"]

    def test_top_level_function_allowed_callers_must_be_a_list_of_strings(self) -> None:
        transform: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools
        weather_tool: Final = {"type": "function", "name": "get_weather", "parameters": {"type": "object"}}

        with pytest.raises(litellm.BadRequestError, match="allowed_callers must be a list of strings"):
            transform(tools=[{**weather_tool, "allowed_callers": "direct"}])
        converted, _ = transform(tools=[{**weather_tool, "allowed_callers": ["direct"]}])
        assert converted[0]["allowed_callers"] == ["direct"]

    def test_custom_tools_stay_deferred_when_tool_search_goes_out(self) -> None:
        result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic/claude-sonnet-5-5",
            input="Patch the README",
            responses_api_request={
                "tools": [
                    {"type": "tool_search", "execution": "server"},
                    {"type": "custom", "name": "apply_patch", "defer_loading": True},
                    {
                        "type": "namespace",
                        "name": "editor",
                        "tools": [{"type": "custom", "name": "insert", "defer_loading": True}],
                    },
                    {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
                ]
            },
            custom_llm_provider="anthropic",
        )

        function_tools: Final = [tool for tool in result["tools"] if tool["type"] == "function"]
        assert {tool["function"]["name"]: tool.get("defer_loading", False) for tool in function_tools} == {
            "apply_patch": True,
            "insert": True,
            "get_weather": False,
        }

    def test_anthropic_tool_search_call_becomes_tool_search_call_item(self) -> None:
        response: Final = _chat_response_with_tool_search_call('{"pattern": "weather|forecast"}')
        with_tool_search: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
            chat_completion_response=response,
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
        )
        without_tool_search: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
                chat_completion_response=response,
                responses_api_request={"tools": _deferred_tools_with_server_tool_search()[1:]},
            )
        )

        assert [item.type for item in with_tool_search] == ["tool_search_call", "function_call"]
        search_call: Final = with_tool_search[0]
        assert isinstance(search_call, OutputToolSearchCall)
        assert search_call.id == "tsc_srvtoolu_01Search"
        assert search_call.call_id == "srvtoolu_01Search"
        assert search_call.arguments == {"pattern": "weather|forecast"}
        assert search_call.execution == "server"
        assert search_call.status == "completed"
        assert with_tool_search[1].name == "get_weather"
        assert [item.type for item in without_tool_search] == ["function_call", "function_call"]

        full_response: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input="What is the weather in Paris right now?",
                responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
                chat_completion_response=response,
            )
        )
        assert [item.type for item in full_response.output] == ["tool_search_call", "function_call"]

    def test_tool_search_call_with_unparseable_arguments_is_incomplete(self) -> None:
        items: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
            chat_completion_response=_chat_response_with_tool_search_call('{"pattern": '),
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
        )

        search_call: Final = items[0]
        assert isinstance(search_call, OutputToolSearchCall)
        assert search_call.status == "incomplete"
        assert search_call.arguments == {}

    def test_tool_search_items_are_not_replayed_to_chat_messages(self) -> None:
        tools: Final = _deferred_tools_with_server_tool_search()
        messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=[
                {"type": "message", "role": "user", "content": "What is the weather in Paris right now?"},
                {
                    "type": "tool_search_call",
                    "id": "tsc_srvtoolu_01Search",
                    "call_id": "srvtoolu_01Search",
                    "arguments": {"pattern": "weather|forecast"},
                    "execution": "server",
                    "status": "completed",
                },
                {
                    "type": "tool_search_output",
                    "id": "tso_srvtoolu_01Search",
                    "call_id": "srvtoolu_01Search",
                    "execution": "server",
                    "status": "completed",
                    "tools": [tools[1]],
                },
                {
                    "type": "function_call",
                    "id": "fc_toolu_01Weather",
                    "call_id": "toolu_01Weather",
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                    "status": "completed",
                },
                {"type": "function_call_output", "call_id": "toolu_01Weather", "output": "18C and sunny"},
            ],
            responses_api_request={"tools": tools},
        )

        assert [message["role"] for message in messages] == ["user", "assistant", "tool"]
        assert [call["id"] for call in messages[1]["tool_calls"]] == ["toolu_01Weather"]
        assert "tool_search" not in json.dumps(messages)

    @pytest.mark.parametrize(
        ("result_content", "status", "loaded_tools"),
        [
            pytest.param(
                {
                    "type": "tool_search_tool_search_result",
                    "tool_references": [
                        {"type": "tool_reference", "tool_name": name}
                        for name in ("get_weather", "finance__get_stock_price", "convert_currency", "not_a_tool")
                    ],
                },
                "completed",
                [
                    _deferred_tools_with_server_tool_search()[1],
                    {**_FINANCE_NAMESPACE, "tools": [_STOCK_PRICE_TOOL, _CONVERT_TOOL]},
                ],
                id="found_tools",
            ),
            pytest.param(
                {"type": "tool_search_tool_result_error", "error_code": "unavailable"},
                "incomplete",
                [],
                id="search_failed",
            ),
        ],
    )
    def test_anthropic_tool_search_result_becomes_a_tool_search_output_of_the_tools_as_sent(
        self,
        result_content: Mapping[str, object],
        status: str,
        loaded_tools: list[Mapping[str, object]],
    ) -> None:
        items: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tools_to_responses_tools(
            chat_completion_response=_chat_response_with_tool_search_result(result_content),
            responses_api_request={
                "tools": [*_deferred_tools_with_server_tool_search()[:2], _FINANCE_NAMESPACE, _UNNAMED_TOOL],
            },
        )

        assert [item.type for item in items] == ["tool_search_call", "tool_search_output", "function_call"]
        search_output: Final = items[1]
        assert isinstance(search_output, OutputToolSearchOutput)
        assert (search_output.call_id, search_output.execution, search_output.status) == (
            "srvtoolu_01Search",
            "server",
            status,
        )
        assert [dict(tool) for tool in search_output.tools] == loaded_tools

    @pytest.mark.parametrize(
        ("model", "custom_llm_provider", "call_id", "output_status", "replayed_call_ids"),
        [
            pytest.param(
                "anthropic/claude-sonnet-5-5",
                "anthropic",
                "srvtoolu_01Search",
                "completed",
                ["srvtoolu_01Search", "toolu_01Weather"],
                id="claude_search_on_anthropic",
            ),
            pytest.param(
                "anthropic/claude-sonnet-5-5",
                "anthropic",
                "srvtoolu_01Search",
                "incomplete",
                ["toolu_01Weather"],
                id="failed_claude_search_on_anthropic",
            ),
            pytest.param(
                "anthropic/claude-sonnet-5-5", "anthropic", None, "completed", ["toolu_01Weather"], id="openai_search"
            ),
            pytest.param(
                "mistral/mistral-small-latest",
                "mistral",
                "srvtoolu_01Search",
                "completed",
                ["toolu_01Weather"],
                id="claude_search_off_anthropic",
            ),
            pytest.param(
                "anthropic/claude-3-7-sonnet-20250219",
                "anthropic",
                "srvtoolu_01Search",
                "completed",
                ["toolu_01Weather"],
                id="claude_search_sent_to_a_claude_without_tool_search",
            ),
        ],
    )
    def test_stateless_tool_search_items_are_replayed_only_for_a_completed_claude_search_on_anthropic(
        self,
        model: str,
        custom_llm_provider: str,
        call_id: str | None,
        output_status: Literal["completed", "incomplete"],
        replayed_call_ids: Sequence[str],
    ) -> None:
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input=cast(  # cast-ok: tool search items are not in the SDK's input TypedDicts
                ResponseInputParam, list(_stateless_tool_search_input(call_id, output_status))
            ),
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
            custom_llm_provider=custom_llm_provider,
        )

        assert [message["role"] for message in request["messages"]] == ["user", "assistant", "tool"]
        assert [call["id"] for call in request["messages"][1]["tool_calls"]] == replayed_call_ids

    @pytest.mark.parametrize(
        ("model", "custom_llm_provider", "replayed_call_ids"),
        [
            pytest.param(
                "anthropic/claude-3-7-sonnet-20250219",
                "anthropic",
                ["srvtoolu_01Search", "toolu_01Weather"],
                id="on_anthropic",
            ),
            pytest.param("mistral/mistral-small-latest", "mistral", ["toolu_01Weather"], id="off_anthropic"),
        ],
    )
    def test_stateless_tool_search_items_follow_anthropics_own_search_tool_on_a_claude_the_cost_map_does_not_flag(
        self, model: str, custom_llm_provider: str, replayed_call_ids: Sequence[str]
    ) -> None:
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input=cast(  # cast-ok: tool search items are not in the SDK's input TypedDicts
                ResponseInputParam, list(_stateless_tool_search_input("srvtoolu_01Search", "completed"))
            ),
            responses_api_request={
                "tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                    *_deferred_tools_with_server_tool_search()[1:],
                ]
            },
            custom_llm_provider=custom_llm_provider,
        )

        assert [call["id"] for call in request["messages"][1]["tool_calls"]] == replayed_call_ids

    @pytest.mark.parametrize(
        "tools",
        [
            pytest.param(_deferred_tools_with_server_tool_search()[1:], id="only_the_tools_it_found"),
            pytest.param(
                [{"type": "tool_search", "execution": "client"}, *_deferred_tools_with_server_tool_search()[1:]],
                id="a_search_the_client_runs",
            ),
            pytest.param([], id="no_tools"),
        ],
    )
    def test_stateless_claude_search_is_dropped_when_the_follow_up_sends_no_search_tool_the_route_runs(
        self, tools: list[dict[str, object]]
    ) -> None:
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic/claude-sonnet-5-5",
            input=cast(  # cast-ok: tool search items are not in the SDK's input TypedDicts
                ResponseInputParam, list(_stateless_tool_search_input("srvtoolu_01Search", "completed"))
            ),
            responses_api_request={"tools": tools},
            custom_llm_provider="anthropic",
        )

        assert [call["id"] for call in request["messages"][1]["tool_calls"]] == ["toolu_01Weather"]

    @pytest.mark.parametrize(
        ("arguments", "search_tool_name"),
        [
            pytest.param({"pattern": "weather"}, "tool_search_tool_regex", id="regex_object"),
            pytest.param({"query": "weather"}, "tool_search_tool_bm25", id="bm25_object"),
            pytest.param('{"query": "weather"}', "tool_search_tool_bm25", id="bm25_json"),
            pytest.param("weather", "tool_search_tool_regex", id="not_json"),
        ],
    )
    def test_stateless_claude_search_is_replayed_under_the_search_tool_its_arguments_belong_to(
        self, arguments: object, search_tool_name: str
    ) -> None:
        items: Final = (
            {**item, "arguments": arguments} if item["type"] == "tool_search_call" else item
            for item in _stateless_tool_search_input("srvtoolu_01Search", "completed")
        )
        request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic/claude-sonnet-5-5",
            input=cast(  # cast-ok: tool search items are not in the SDK's input TypedDicts
                ResponseInputParam, list(items)
            ),
            responses_api_request={"tools": _deferred_tools_with_server_tool_search()},
            custom_llm_provider="anthropic",
        )

        assert [(call["id"], call["function"]["name"]) for call in request["messages"][1]["tool_calls"]] == [
            ("srvtoolu_01Search", search_tool_name),
            ("toolu_01Weather", "get_weather"),
        ]

    def test_transform_local_shell_tools_dropped(self) -> None:
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=[{"type": "local_shell"}]
        )

        assert result_tools == []
        assert web_search_options is None

    def test_transform_custom_tools_to_function_tools(self):
        """Test that custom (freeform/grammar) tools are converted to function tools"""
        custom_tool = {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a patch to files",
            "format": {
                "type": "grammar",
                "syntax": "lark",
                "definition": "start: begin_patch hunk+ end_patch",
            },
        }

        tools = [custom_tool]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert - custom tool is converted to a function tool
        assert len(result_tools) == 1
        assert result_tools[0]["type"] == "function"
        assert result_tools[0]["function"]["name"] == "apply_patch"
        assert "content" in result_tools[0]["function"]["parameters"]["properties"]
        assert result_tools[0]["function"]["parameters"]["required"] == ["content"]
        assert "begin_patch" in result_tools[0]["function"]["description"]
        assert web_search_options is None

    def test_transform_custom_tools_without_format(self):
        """Test that custom tools without format info are still converted"""
        custom_tool = {
            "type": "custom",
            "name": "exec",
            "description": "Execute code",
        }

        tools = [custom_tool]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        assert result_tools[0]["type"] == "function"
        assert result_tools[0]["function"]["name"] == "exec"
        assert result_tools[0]["function"]["description"] == "Execute code"

    def test_transform_custom_tools_preserves_allowed_callers(self):
        """allowed_callers on a custom tool gates direct model invocation in the
        Anthropic adapter, so it must survive the custom->function conversion."""
        custom_tool = {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a patch to files",
            "allowed_callers": ["exec"],
        }

        tools = [custom_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        assert result_tools[0]["type"] == "function"
        assert result_tools[0]["allowed_callers"] == ["exec"]

    def test_transform_custom_tools_without_allowed_callers(self):
        """A custom tool without allowed_callers must not synthesize the field."""
        custom_tool = {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a patch to files",
        }

        tools = [custom_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        assert "allowed_callers" not in result_tools[0]

    def test_transform_custom_tools_rejects_invalid_allowed_callers(self):
        """Invalid allowed_callers must raise rather than silently dropping the
        provider-side allowlist."""
        custom_tool = {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a patch to files",
            "allowed_callers": "exec",
        }

        tools = [custom_tool]

        with pytest.raises(litellm.BadRequestError, match="allowed_callers must be a list of strings"):
            LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

    def test_transform_web_search_tools_to_web_search_options(self):
        """Test that web_search tools are converted to web_search_options"""
        web_search_tool = {
            "type": "web_search_preview",
            "search_context_size": "medium",
            "user_location": {"country": "US"},
        }

        tools = [web_search_tool]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 0  # Web search is not added to tools
        assert web_search_options is not None
        assert web_search_options.get("search_context_size") == "medium"
        assert web_search_options.get("user_location") == {"country": "US"}

    def test_transform_function_tools_with_anthropic_specific_fields(self):
        """Test that Anthropic-specific fields are preserved in function tools"""
        function_tool = {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather for a location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
            "cache_control": {"type": "ephemeral"},
            "defer_loading": True,
            "allowed_callers": ["user"],
            "input_examples": [{"location": "San Francisco"}],
        }

        tools = [function_tool]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["type"] == "function"
        assert result_tool["function"]["name"] == "get_weather"
        assert result_tool["function"]["description"] == "Get weather for a location"
        assert result_tool["cache_control"] == {"type": "ephemeral"}
        assert result_tool["defer_loading"] is True
        assert result_tool["allowed_callers"] == ["user"]
        assert result_tool["input_examples"] == [{"location": "San Francisco"}]
        assert web_search_options is None

    def test_transform_function_tools_with_cache_control_only(self):
        """Test that cache_control field is preserved when present"""
        function_tool = {
            "type": "function",
            "name": "search",
            "description": "Search function",
            "parameters": {"type": "object"},
            "cache_control": {"type": "ephemeral"},
        }

        tools = [function_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert "cache_control" in result_tool
        assert result_tool["cache_control"]["type"] == "ephemeral"

    def test_transform_function_tools_without_anthropic_fields(self):
        """Test that function tools work when anthropic-specific fields are not present"""
        function_tool = {
            "type": "function",
            "name": "simple_function",
            "description": "A simple function",
            "parameters": {
                "type": "object",
                "properties": {"param": {"type": "string"}},
            },
        }

        tools = [function_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["type"] == "function"
        assert result_tool["function"]["name"] == "simple_function"
        # Anthropic-specific fields should not be present
        assert "cache_control" not in result_tool
        assert "defer_loading" not in result_tool
        assert "allowed_callers" not in result_tool
        assert "input_examples" not in result_tool
        assert "eager_input_streaming" not in result_tool

    @pytest.mark.parametrize("eager_input_streaming", [True, False])
    def test_transform_function_tools_forwards_eager_input_streaming(self, eager_input_streaming: bool) -> None:
        function_tool: Final = {
            "type": "function",
            "name": "write_file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            "eager_input_streaming": eager_input_streaming,
        }

        result_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=[function_tool]
        )

        assert result_tools[0]["eager_input_streaming"] is eager_input_streaming

    @pytest.mark.parametrize("eager_input_streaming", [True, False])
    def test_chat_completion_tools_to_responses_tools_keeps_eager_input_streaming(
        self, eager_input_streaming: bool
    ) -> None:
        chat_tool: Final = {
            "type": "function",
            "function": {"name": "write_file", "parameters": {"type": "object"}},
            "eager_input_streaming": eager_input_streaming,
        }

        result_tools: Final = (
            LiteLLMCompletionResponsesConfig.transform_chat_completion_tool_params_to_responses_api_tools([chat_tool])
        )

        assert result_tools[0]["eager_input_streaming"] is eager_input_streaming

    def test_transform_code_execution_tools(self):
        """Test that code_execution tools are passed through as-is"""
        code_execution_tool = {
            "type": "code_execution_20250825",
            "name": "python_code_execution",
        }

        tools = [code_execution_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        assert result_tools[0]["type"] == "code_execution_20250825"

    def test_transform_tool_search_tools(self):
        """Test that tool_search tools are passed through as-is"""
        tool_search_regex = {
            "name": "tool_search_tool_regex",
            "description": "Search tools using regex",
        }

        tool_search_bm25 = {
            "name": "tool_search_tool_bm25",
            "description": "Search tools using BM25",
        }

        tools = [tool_search_regex, tool_search_bm25]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 2
        assert result_tools[0]["name"] == "tool_search_tool_regex"
        assert result_tools[1]["name"] == "tool_search_tool_bm25"

    def test_transform_mixed_tools_list(self):
        """Test transforming a mixed list of different tool types"""
        from litellm.types.llms.vertex_ai import VertexToolName

        tools = [
            # Regular function tool with anthropic fields
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object"},
                "cache_control": {"type": "ephemeral"},
            },
            # MCP tool
            {"type": "mcp", "server_label": "zapier"},
            # Web search tool
            {"type": "web_search_preview", "search_context_size": "high"},
            # Vertex AI tool
            {VertexToolName.CODE_EXECUTION.value: {}},
        ]

        # Execute
        (
            result_tools,
            web_search_options,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 3  # function, mcp, vertex (web_search becomes options)
        assert web_search_options is not None

        # Check function tool
        func_tools = [t for t in result_tools if t.get("type") == "function"]
        assert len(func_tools) == 1
        assert func_tools[0]["cache_control"]["type"] == "ephemeral"

        # Check MCP tool
        mcp_tools = [t for t in result_tools if t.get("type") == "mcp"]
        assert len(mcp_tools) == 1

        # Check web search was converted to options
        assert web_search_options.get("search_context_size") == "high"

    def test_transform_function_tools_parameters_with_missing_type(self):
        """Test that parameters get 'type': 'object' added if missing"""
        function_tool = {
            "type": "function",
            "name": "test_function",
            "description": "Test function",
            "parameters": {"properties": {"arg": {"type": "string"}}},
        }

        tools = [function_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["function"]["parameters"]["type"] == "object"
        assert "properties" in result_tool["function"]["parameters"]

    def test_transform_function_tools_parameters_keep_client_key_order(self):
        tools = [
            {
                "type": "function",
                "name": "a",
                "parameters": {"properties": {"arg": {"type": "string"}}, "required": ["arg"]},
            },
            {"type": "function", "name": "b", "parameters": {"type": "object", "properties": {}}},
        ]

        result_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=tools
        )

        assert list(result_tools[0]["function"]["parameters"]) == ["properties", "required", "type"]
        assert list(result_tools[1]["function"]["parameters"]) == ["type", "properties"]

    def test_transform_function_tools_empty_parameters(self):
        """Test that empty parameters get 'type': 'object' added"""
        function_tool = {
            "type": "function",
            "name": "test_function",
            "description": "Test function",
            "parameters": {},
        }

        tools = [function_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["function"]["parameters"]["type"] == "object"

    def test_transform_function_tools_missing_parameters(self):
        """Test that missing parameters get default 'type': 'object' added"""
        function_tool = {
            "type": "function",
            "name": "test_function",
            "description": "Test function",
        }

        tools = [function_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["function"]["parameters"]["type"] == "object"

    def test_transform_function_tools_preserves_existing_type(self):
        """Test that existing 'type': 'object' in parameters is preserved"""
        function_tool = {
            "type": "function",
            "name": "test_function",
            "description": "Test function",
            "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}},
        }

        tools = [function_tool]

        # Execute
        (
            result_tools,
            _,
        ) = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

        # Assert
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["function"]["parameters"]["type"] == "object"
        assert "properties" in result_tool["function"]["parameters"]
        assert result_tool["function"]["parameters"]["properties"]["arg"]["type"] == "string"

    def test_bedrock_anthropic_drops_derived_web_search_options(self):
        """
        Regression for LIT-3858: a Responses web_search tool becomes a derived
        web_search_options param. Bedrock Anthropic models do not support it, so on the
        chat-completion bridge it must be dropped (so litellm doesn't raise
        UnsupportedParamsError) without the caller setting drop_params.
        """
        responses_api_request = {
            "tools": [{"type": "web_search", "external_web_access": False}],
        }

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            input="hi",
            responses_api_request=responses_api_request,
            custom_llm_provider="bedrock",
        )

        assert "web_search_options" not in result

    def test_bedrock_converse_provider_drops_derived_web_search_options(self):
        """
        Regression for the ``bedrock_converse`` alias: routing a Bedrock Converse model resolves
        to custom_llm_provider='bedrock_converse' with model='bedrock/converse/...'. The derived
        web_search_options must still be dropped on this route, not just the bare 'bedrock' one.
        """
        responses_api_request = {
            "tools": [{"type": "web_search", "external_web_access": False}],
        }

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="bedrock/converse/us.anthropic.claude-sonnet-4-6",
            input="hi",
            responses_api_request=responses_api_request,
            custom_llm_provider="bedrock_converse",
        )

        assert "web_search_options" not in result

    def test_bedrock_nova_keeps_derived_web_search_options(self):
        """Nova models map web_search_options to a nova_grounding systemTool, so keep it."""
        responses_api_request = {
            "tools": [{"type": "web_search", "search_context_size": "high"}],
        }

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="amazon.nova-pro-v1:0",
            input="hi",
            responses_api_request=responses_api_request,
            custom_llm_provider="bedrock",
        )

        assert result.get("web_search_options") is not None

    def test_supported_provider_keeps_derived_web_search_options(self):
        """A provider whose config lists web_search_options (e.g. OpenAI) keeps it untouched."""
        responses_api_request = {
            "tools": [{"type": "web_search", "search_context_size": "high"}],
        }

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="gpt-4o",
            input="hi",
            responses_api_request=responses_api_request,
            custom_llm_provider="openai",
        )

        assert result.get("web_search_options") is not None

    def test_unsupported_non_bedrock_provider_drops_derived_web_search_options(self):
        """
        The drop is provider-agnostic, not hardcoded to Bedrock: any provider whose config
        does not list web_search_options (e.g. Cohere) drops the derived param. This fails if
        the drop is ever re-scoped to a single provider.
        """
        responses_api_request = {
            "tools": [{"type": "web_search", "search_context_size": "high"}],
        }

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="command-r",
            input="hi",
            responses_api_request=responses_api_request,
            custom_llm_provider="cohere",
        )

        assert "web_search_options" not in result

    def test_transform_nested_namespace_tools_to_function_tools(self):
        """Codex Responses namespace tools contain nested functions that chat
        providers need as flattened function names."""
        namespace_tool = {
            "type": "namespace",
            "name": "collaboration",
            "description": "Multi-agent tools",
            "tools": [
                {
                    "type": "function",
                    "name": "spawn_agent",
                    "description": "Spawn an agent",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_name": {"type": "string"},
                            "message": {"type": "string"},
                        },
                        "required": ["task_name", "message"],
                    },
                }
            ],
        }

        result_tools, web_search_options = (
            LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
                tools=[namespace_tool]
            )
        )

        assert web_search_options is None
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["type"] == "function"
        assert result_tool["function"]["name"] == "collaboration__spawn_agent"
        assert result_tool["function"]["parameters"] == namespace_tool["tools"][0]["parameters"]
        assert result_tool["function"]["description"] == "Multi-agent tools\n\nSpawn an agent"

    def test_transform_namespace_tools_are_json_serializable(self):
        """Outbound chat payloads go through json.dumps, which rejects MappingProxyType."""
        namespace_tool = {
            "type": "namespace",
            "name": "mcp__everything",
            "description": "MCP tools",
            "tools": [
                {
                    "type": "function",
                    "name": "get_sum",
                    "description": "Add two numbers",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                        "required": ["a", "b"],
                    },
                }
            ],
        }

        result_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=[namespace_tool]
        )

        assert "mcp__everything__get_sum" in json.dumps(result_tools)

    def test_function_call_echo_requalifies_namespace_tool_name(self):
        """Codex echoes restored history items as short name plus namespace; the
        outbound chat tool_call must use the flattened name the provider was given."""
        messages = LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
            function_call={
                "type": "function_call",
                "name": "get_sum",
                "namespace": "mcp__everything",
                "call_id": "call_1",
                "arguments": '{"a": 21, "b": 21}',
            }
        )

        assert messages[0]["tool_calls"][0]["function"]["name"] == "mcp__everything__get_sum"

    def test_function_call_echo_with_namespace_equal_to_name_keeps_bare_name(self):
        """The Agents SDK echoes a deferred top-level call with namespace == name. The provider
        was given the bare tool name, so the outbound chat tool_call must not become
        "get_reporting_categories__get_reporting_categories"."""
        messages = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=[
                {
                    "type": "function_call",
                    "name": "get_reporting_categories",
                    "namespace": "get_reporting_categories",
                    "call_id": "call_3",
                    "arguments": '{"market": "KR-MFDS"}',
                }
            ],
            responses_api_request={
                "tools": [{"type": "function", "name": "get_reporting_categories", "defer_loading": True}]
            },
        )

        assert [call["function"]["name"] for call in messages[0]["tool_calls"]] == ["get_reporting_categories"]

    def test_function_call_echo_with_namespace_equal_to_name_keeps_bare_name_without_request_tools(self):
        """Stored history (previous_response_id) is rebuilt with no request tools. A deferred call echoed
        there still carries namespace == name and must go to the provider under its bare name, not
        "get_reporting_categories__get_reporting_categories"."""
        messages = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=[
                {
                    "type": "function_call",
                    "name": "get_reporting_categories",
                    "namespace": "get_reporting_categories",
                    "call_id": "call_7",
                    "arguments": "{}",
                }
            ],
            responses_api_request={},
        )

        assert [call["function"]["name"] for call in messages[0]["tool_calls"]] == ["get_reporting_categories"]

    def test_function_call_echo_from_namespace_with_member_of_same_name_keeps_qualified_name(self):
        """A namespace "search" with a member "search" is advertised as the chat tool
        "search__search" and comes back as name == namespace == "search". Its echo must
        still join, or the provider gets a call to a tool it was never given."""
        tools = [
            {
                "type": "namespace",
                "name": "search",
                "description": "Search tools",
                "tools": [{"type": "function", "name": "search", "defer_loading": True}],
            }
        ]
        messages = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=[
                {
                    "type": "function_call",
                    "name": "search",
                    "namespace": "search",
                    "call_id": "call_4",
                    "arguments": "{}",
                }
            ],
            responses_api_request={"tools": tools},
        )

        assert [call["function"]["name"] for call in messages[0]["tool_calls"]] == ["search__search"]
        assert LiteLLMCompletionResponsesConfig.deferred_top_level_names(tools) == frozenset()

    def test_deferred_top_level_name_shared_with_self_named_namespace_member_stays_qualified(self):
        """When a deferred top-level "search" and a namespace "search" with a member "search"
        are both in the request, namespace == name cannot tell them apart. Neither direction
        uses that shape for the top-level tool, so the namespace member keeps its round trip."""
        tools = [
            {"type": "function", "name": "search", "defer_loading": True},
            {"type": "function", "name": "lookup", "defer_loading": True},
            {
                "type": "namespace",
                "name": "search",
                "description": "Search tools",
                "tools": [{"type": "function", "name": "search"}],
            },
        ]

        assert LiteLLMCompletionResponsesConfig.deferred_top_level_names(tools) == frozenset({"lookup"})
        assert dict(LiteLLMCompletionResponsesConfig.namespace_tool_name_map(tools)) == {
            "search__search": NamespaceMember("search", "search"),
            "lookup": DeferredTopLevelTool("lookup"),
        }
        messages = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=[
                {"type": "function_call", "name": "search", "namespace": "search", "call_id": "c5", "arguments": "{}"},
                {"type": "function_call", "name": "lookup", "namespace": "lookup", "call_id": "c6", "arguments": "{}"},
            ],
            responses_api_request={"tools": tools},
        )

        assert [call["function"]["name"] for call in messages[0]["tool_calls"]] == ["search__search", "lookup"]

    def test_custom_tool_call_echo_keeps_short_name(self):
        """Custom tools stay advertised under their short name, so a namespace on
        a custom_tool_call echo is routing metadata and must not be prefixed."""
        messages = LiteLLMCompletionResponsesConfig._transform_responses_api_function_call_to_chat_completion_message(
            function_call={
                "type": "custom_tool_call",
                "name": "apply_patch",
                "namespace": "mcp__everything",
                "call_id": "call_2",
                "input": "patch body",
            }
        )

        assert messages[0]["tool_calls"][0]["function"]["name"] == "apply_patch"

    @pytest.mark.parametrize("nested", [True, False])
    def test_transform_namespace_tools_preserves_allowed_callers(self, nested):
        function_tool = {
            "type": "function",
            "name": "spawn_agent",
            "parameters": {"type": "object", "properties": {}},
            "allowed_callers": ["code_execution_20250825"],
        }
        namespace_tool = (
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [function_tool],
            }
            if nested
            else {**function_tool, "type": "namespace"}
        )

        result_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=[namespace_tool]
        )

        assert result_tools[0]["allowed_callers"] == ["code_execution_20250825"]

    @pytest.mark.parametrize("nested", [True, False])
    def test_transform_namespace_tools_rejects_invalid_allowed_callers(self, nested):
        function_tool = {
            "type": "function",
            "name": "spawn_agent",
            "parameters": {"type": "object", "properties": {}},
            "allowed_callers": "code_execution_20250825",
        }
        namespace_tool = (
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [function_tool],
            }
            if nested
            else {**function_tool, "type": "namespace"}
        )

        with pytest.raises(litellm.BadRequestError, match="allowed_callers must be a list of strings"):
            LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
                tools=[namespace_tool]
            )

    def test_transform_flat_namespace_tools_to_function_tools(self):
        namespace_tool = {
            "type": "namespace",
            "name": "mcp__node_repl",
            "description": "Run JavaScript in the node REPL",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "JavaScript source to evaluate",
                    }
                },
                "required": ["code"],
            },
        }

        result_tools, web_search_options = (
            LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
                tools=[namespace_tool]
            )
        )

        assert web_search_options is None
        assert len(result_tools) == 1
        result_tool = result_tools[0]
        assert result_tool["type"] == "function"
        assert result_tool["function"]["name"] == "mcp__node_repl"
        assert result_tool["function"]["description"] == "Run JavaScript in the node REPL"
        assert result_tool["function"]["parameters"] == namespace_tool["parameters"]

    def test_namespace_tool_name_map_accepts_unique_unqualified_tool_names(self):
        """Some chat providers return the nested tool name without its namespace."""
        namespace_tool = {
            "type": "namespace",
            "name": "collaboration",
            "tools": [
                {
                    "type": "function",
                    "name": "wait_agent",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        }

        result = LiteLLMCompletionResponsesConfig.namespace_tool_name_map([namespace_tool])

        assert result["collaboration__wait_agent"] == NamespaceMember("collaboration", "wait_agent")
        assert result["wait_agent"] == NamespaceMember("collaboration", "wait_agent")

    def test_namespace_tool_name_map_drops_ambiguous_unqualified_names(self):
        tools = [
            {"type": "function", "name": "ordinary"},
            {
                "type": "namespace",
                "name": "alpha",
                "tools": [
                    {
                        "type": "function",
                        "name": "run",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            },
            {
                "type": "namespace",
                "name": "beta",
                "tools": [
                    {"type": "namespace", "name": "ignored"},
                    {
                        "type": "function",
                        "name": "run",
                        "parameters": {"type": "object", "properties": {}},
                    },
                ],
            },
            {
                "type": "namespace",
                "name": "gamma",
                "tools": [
                    {
                        "type": "function",
                        "name": "run",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            },
        ]

        result = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(tools)

        assert result["alpha__run"] == NamespaceMember("alpha", "run")
        assert result["beta__run"] == NamespaceMember("beta", "run")
        assert result["gamma__run"] == NamespaceMember("gamma", "run")
        assert "run" not in result

    def test_namespace_tool_name_map_keeps_the_object_tools_beside_a_malformed_entry(self):
        tools = LiteLLMCompletionResponsesConfig.request_tools(
            {
                "tools": [
                    {
                        "type": "namespace",
                        "name": "ns",
                        "tools": [{"type": "function", "name": "a"}, "junk"],
                    },
                    "junk",
                    {"type": "function", "name": "top", "defer_loading": True},
                ]
            }
        )

        assert LiteLLMCompletionResponsesConfig.namespace_tool_name_map(tools) == {
            "ns__a": NamespaceMember("ns", "a"),
            "a": NamespaceMember("ns", "a"),
            "top": DeferredTopLevelTool("top"),
        }

    def test_namespace_tool_name_map_drops_top_level_function_collision(self):
        tools = [
            {"type": "function", "name": "run", "parameters": {"type": "object"}},
            {
                "type": "namespace",
                "name": "admin",
                "tools": [
                    {
                        "type": "function",
                        "name": "run",
                        "parameters": {"type": "object"},
                    }
                ],
            },
        ]

        result = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(tools)

        assert result["admin__run"] == NamespaceMember("admin", "run")
        assert "run" not in result

    def test_namespace_tool_name_map_prefers_a_sent_name_over_another_members_bare_name(self):
        tools = [
            {
                "type": "namespace",
                "name": "x",
                "tools": [{"type": "function", "name": "foo", "parameters": {"type": "object"}}],
            },
            {
                "type": "namespace",
                "name": "y",
                "tools": [{"type": "function", "name": "x__foo", "parameters": {"type": "object"}}],
            },
        ]

        result = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(tools)

        assert result["x__foo"] == NamespaceMember("x", "foo")
        assert result["y__x__foo"] == NamespaceMember("y", "x__foo")

    def test_transform_tools_rejects_flattened_name_collision(self):
        tools = [
            {
                "type": "function",
                "name": "admin__run",
                "parameters": {"type": "object"},
            },
            {
                "type": "namespace",
                "name": "admin",
                "tools": [
                    {
                        "type": "function",
                        "name": "run",
                        "parameters": {"type": "object"},
                    }
                ],
            },
        ]

        with pytest.raises(
            litellm.BadRequestError,
            match="Top-level function names conflict with flattened namespace tools: admin__run",
        ):
            LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(tools=tools)

    def test_restore_namespace_tool_name_leaves_unknown_tool_unchanged(self):
        tool_name, namespace = LiteLLMCompletionResponsesConfig._restore_namespace_tool_name(
            "mcp__node_repl",
            {},
        )

        assert tool_name == "mcp__node_repl"
        assert namespace is None

    def test_transform_nested_namespace_ignores_non_function_subtools(self):
        namespace_tool = {
            "type": "namespace",
            "name": "collaboration",
            "tools": [
                "ignored",
                {"type": "namespace", "name": "ignored"},
                {"type": "web_search", "name": "ignored"},
                {
                    "type": "function",
                    "name": "spawn_agent",
                    "parameters": {"properties": {"task_name": {"type": "string"}}},
                },
            ],
        }

        result_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=[namespace_tool]
        )

        assert len(result_tools) == 1
        assert result_tools[0]["function"]["name"] == "collaboration__spawn_agent"
        assert result_tools[0]["function"]["parameters"] == {
            "properties": {"task_name": {"type": "string"}},
            "type": "object",
        }

    def test_transform_nested_namespace_custom_tool_becomes_a_content_function_under_its_short_name(self):
        namespace_tool = {
            "type": "namespace",
            "name": "functions",
            "description": "Codex shell tools.",
            "tools": [
                {
                    "type": "custom",
                    "name": "exec",
                    "description": "Runs a shell command.",
                    "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
                },
            ],
        }

        result_tools, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(
            tools=[namespace_tool]
        )

        assert len(result_tools) == 1
        function = result_tools[0]["function"]
        assert function["name"] == "exec"
        assert function["description"].startswith("Codex shell tools.")
        assert "Runs a shell command." in function["description"]
        assert "start: /.+/" in function["description"]
        assert function["parameters"]["required"] == ["content"]
        assert function["parameters"]["properties"]["content"]["type"] == "string"

    @pytest.mark.parametrize(
        "model, custom_llm_provider",
        [
            ("bedrock/converse/global.anthropic.claude-sonnet-5", "bedrock_converse"),
            ("anthropic.claude-sonnet-4-5-20250929-v1:0", "bedrock"),
            ("claude-sonnet-5", "vertex_ai"),
            ("moonshotai.kimi-k2-thinking", "bedrock_mantle"),
        ],
    )
    def test_reasoning_summary_still_yields_a_string_reasoning_effort(self, model, custom_llm_provider):
        """
        A Responses request carrying ``reasoning.summary`` must still reach a chat provider as a
        plain ``reasoning_effort`` string. ``summary`` is Responses-only, and forwarding the whole
        object turns reasoning off: Bedrock Converse and Claude on Vertex silently discard a
        non-string ``reasoning_effort``, and Bedrock Mantle rejects the request outright.
        """
        responses_api_request = {"reasoning": {"effort": "medium", "summary": "auto"}}

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="hi",
            responses_api_request=responses_api_request,
            custom_llm_provider=custom_llm_provider,
        )

        assert result["reasoning_effort"] == "medium"

    @pytest.mark.parametrize(
        "model, custom_llm_provider",
        [("gemini-3.1-pro-preview", "vertex_ai"), ("gemini-2.5-flash", "gemini")],
    )
    @pytest.mark.parametrize(
        "reasoning, sends_thoughts",
        [({"effort": "medium", "summary": "auto"}, True), ({"effort": "medium"}, False)],
    )
    def test_a_summary_ask_turns_gemini_thoughts_on_over_the_gateway_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        custom_llm_provider: str,
        reasoning: dict[str, str],
        sends_thoughts: bool,
    ) -> None:
        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
        from litellm.utils import reasoning_effort_with_summary_alias

        monkeypatch.setattr(litellm, "gemini_include_thoughts_default", False)
        bridged: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="hi",
            responses_api_request={"reasoning": reasoning},
            custom_llm_provider=custom_llm_provider,
        )

        gemini: Final = VertexGeminiConfig()
        reasoning_effort: Final = reasoning_effort_with_summary_alias(
            bridged["reasoning_effort"], bridged, accepts_summary=gemini.accepts_reasoning_summary_in_reasoning_effort
        )
        mapped: Final = gemini.map_openai_params({"reasoning_effort": reasoning_effort}, {}, model, True)

        assert mapped["thinkingConfig"]["includeThoughts"] is sends_thoughts
        assert bridged["reasoning_effort"] == "medium"

    @pytest.mark.parametrize(
        "model, custom_llm_provider",
        [
            ("gpt-5.4-pro", "azure_ai"),
            ("gpt-5", "openai"),
            ("gpt-5.1", "openai"),
            ("gpt-5", "azure"),
        ],
    )
    def test_bridged_model_carries_the_summary_as_an_alias(self, model, custom_llm_provider):
        """
        ``summary`` reaches a bridged model through the ``reasoning_summary`` alias, never smuggled
        inside ``reasoning_effort``. ``litellm.completion`` reads that alias back with
        ``peek_reasoning_summary_aliases`` and reassembles ``{effort, summary}``, so the far end
        gets the same object it always did while no chat provider ever sees a non-string effort.
        """
        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="hi",
            responses_api_request={"reasoning": {"effort": "medium", "summary": "auto"}},
            custom_llm_provider=custom_llm_provider,
        )

        assert result["reasoning_effort"] == "medium"
        assert result["reasoning_summary"] == "auto"

    @pytest.mark.parametrize(
        "model, custom_llm_provider",
        [
            ("gpt-5", "openai"),
            ("gpt-5.1", "openai"),
            ("gpt-5", "azure"),
        ],
    )
    def test_gpt_5_summary_survives_the_bridge_it_claims_to_take(self, model, custom_llm_provider):
        """
        Regression for the probe disagreeing with the real decision. The transform asked
        ``responses_api_bridge_check`` with ``reasoning_summary`` taken straight off the Responses
        object, but ``litellm.completion`` reads it from ``optional_params`` via
        ``peek_reasoning_summary_aliases``, which the bridged request never populated. So these
        models answered "bridging" to the probe and "not bridging" for real, and the object landed
        on Chat Completions, which only takes a string. Emitting the alias makes the two agree.
        """
        from litellm.main import responses_api_bridge_check
        from litellm.utils import get_optional_params, peek_reasoning_summary_aliases

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="hi",
            responses_api_request={"reasoning": {"effort": "medium", "summary": "auto"}},
            custom_llm_provider=custom_llm_provider,
        )
        optional_params = get_optional_params(
            model=model,
            custom_llm_provider=custom_llm_provider,
            reasoning_effort=result["reasoning_effort"],
            reasoning_summary=result["reasoning_summary"],
        )
        model_info, _ = responses_api_bridge_check(
            model=model,
            custom_llm_provider=custom_llm_provider,
            reasoning_effort=result["reasoning_effort"],
            reasoning_summary=peek_reasoning_summary_aliases(optional_params),
        )

        assert model_info.get("mode") == "responses"

    def test_a_failing_bridge_probe_falls_back_to_the_string_effort(self, monkeypatch):
        """
        The probe is a capability question, so a model-info lookup blowing up must not fail the
        request. It degrades to the chat-safe form: a string effort and no alias.
        """
        import litellm.main

        def _boom(**_kwargs):
            raise RuntimeError("model info unavailable")

        monkeypatch.setattr(litellm.main, "responses_api_bridge_check", _boom)

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="gpt-5.4-pro",
            input="hi",
            responses_api_request={"reasoning": {"effort": "medium", "summary": "auto"}},
            custom_llm_provider="azure_ai",
        )

        assert result["reasoning_effort"] == "medium"
        assert "reasoning_summary" not in result

    @pytest.mark.parametrize(
        "reasoning, expected",
        [
            ({"effort": "high"}, "high"),
            ("low", "low"),
            ({"summary": "auto"}, None),
            ({}, None),
            (None, None),
        ],
    )
    def test_reasoning_param_shapes_map_to_reasoning_effort(self, reasoning, expected):
        """
        An object without ``effort`` carries nothing Chat Completions can use, so no
        ``reasoning_effort`` is sent at all (the bridge drops None-valued params).
        """
        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            input="hi",
            responses_api_request={"reasoning": reasoning},
            custom_llm_provider="bedrock",
        )

        assert result.get("reasoning_effort") == expected
        assert ("reasoning_effort" in result) is (expected is not None)

    @pytest.mark.parametrize(
        "model, expected_thinking",
        [
            ("global.anthropic.claude-sonnet-5", {"type": "adaptive"}),
            (
                "anthropic.claude-sonnet-4-5-20250929-v1:0",
                {"type": "enabled", "budget_tokens": 2048},
            ),
        ],
    )
    def test_reasoning_summary_still_enables_thinking_on_bedrock(self, model, expected_thinking):
        """
        End to end through Bedrock Converse's own param mapping: the effort a Responses request asks
        for must survive into ``thinking``, whether the model takes an adaptive effort or a legacy
        token budget. Forwarding the object instead leaves ``thinking`` unset and the model never
        reasons, which is the failure this guards.
        """
        from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

        bridged = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="hi",
            responses_api_request={"reasoning": {"effort": "medium", "summary": "auto"}},
            custom_llm_provider="bedrock",
        )

        mapped = AmazonConverseConfig().map_openai_params(
            {"reasoning_effort": bridged["reasoning_effort"]}, {}, model, True
        )

        assert expected_thinking.items() <= mapped["thinking"].items()

    def test_bedrock_anthropic_responses_tools_yield_only_function_toolspec(self):
        """
        End-to-end (no network) of the LIT-3858 acceptance criterion: the mixed tools array
        is transformed for a Bedrock Anthropic model, then fed through the Bedrock tool layer.
        The derived web_search_options is dropped, and toolConfig contains only the function
        tool, never the web_search/image_generation/namespace built-ins as junk toolSpecs.
        """
        from litellm.litellm_core_utils.prompt_templates.factory import (
            _bedrock_tools_pt,
        )

        model = "anthropic.claude-sonnet-4-5-20250929-v1:0"
        responses_api_request = {
            "tools": [
                {
                    "type": "function",
                    "name": "noop",
                    "description": "x",
                    "parameters": {"type": "object", "properties": {}},
                },
                {"type": "web_search", "external_web_access": False},
                {"type": "image_generation", "output_format": "png"},
                {"type": "namespace", "name": "grp", "description": "g", "tools": []},
            ],
        }

        result = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input="hi",
            responses_api_request=responses_api_request,
            custom_llm_provider="bedrock",
        )

        assert "web_search_options" not in result

        bedrock_tool_blocks = _bedrock_tools_pt(tools=result["tools"], model=model)
        names = [block["toolSpec"]["name"] for block in bedrock_tool_blocks if "toolSpec" in block]
        assert names == ["noop"]
        assert not any(name.startswith("litellm_unnamed_tool_") for name in names)


class TestUsageTransformation:
    """Test cases for usage transformation from Chat Completion to Responses API format"""

    def test_transform_usage_with_cached_tokens_anthropic(self):
        """Test that cached_tokens from Anthropic are properly transformed to input_tokens_details"""
        # Setup: Simulate Anthropic usage with cache_read_input_tokens
        usage = Usage(
            prompt_tokens=13,
            completion_tokens=27,
            total_tokens=40,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=5,  # From Anthropic cache_read_input_tokens
                text_tokens=8,
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-sonnet-4",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        # Execute
        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        # Assert
        assert response_usage.input_tokens == 13
        assert response_usage.output_tokens == 27
        assert response_usage.total_tokens == 40
        assert response_usage.input_tokens_details is not None
        assert response_usage.input_tokens_details.cached_tokens == 5
        assert response_usage.input_tokens_details.text_tokens == 8
        assert {"cache_write_tokens", "cache_write_tokens_details"}.isdisjoint(
            response_usage.input_tokens_details.model_dump()
        )

    def test_transform_usage_with_cached_tokens_gemini(self):
        """Test that cached_tokens from Gemini are properly transformed to input_tokens_details"""
        # Setup: Simulate Gemini usage with cachedContentTokenCount
        usage = Usage(
            prompt_tokens=9,
            completion_tokens=27,
            total_tokens=36,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=3,  # From Gemini cachedContentTokenCount
                text_tokens=6,
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-2.0-flash",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        # Execute
        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        # Assert
        assert response_usage.input_tokens == 9
        assert response_usage.output_tokens == 27
        assert response_usage.total_tokens == 36
        assert response_usage.input_tokens_details is not None
        assert response_usage.input_tokens_details.cached_tokens == 3
        assert response_usage.input_tokens_details.text_tokens == 6

    def test_transform_usage_preserves_cache_write_tokens(self):
        """Regression for #34801: the chat-completions to Responses bridge dropped
        cache-write tokens, so cache-creation billing disappeared on that route."""
        usage = Usage(
            prompt_tokens=1000,
            completion_tokens=10,
            total_tokens=1010,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=100,
                cache_write_tokens=800,
            ),
        )

        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=usage
        )

        assert response_usage.input_tokens_details is not None
        assert response_usage.input_tokens_details.cached_tokens == 100
        assert getattr(response_usage.input_tokens_details, "cache_write_tokens", None) == 800
        assert response_usage.input_tokens_details.model_dump()["cache_write_tokens"] == 800

    @pytest.mark.parametrize("as_dict", [True, False])
    def test_transform_usage_keeps_fast_speed_pricing_through_the_responses_roundtrip(
        self, monkeypatch: pytest.MonkeyPatch, as_dict: bool
    ):
        """Regression for #53540: the Responses bridge dropped usage.speed, so fast mode priced at the standard rate."""
        from litellm.responses.utils import ResponseAPILoggingUtils

        monkeypatch.setitem(
            litellm.model_cost,
            "fast-speed-roundtrip-model",
            {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "litellm_provider": "anthropic",
                "mode": "chat",
                "provider_specific_entry": {"fast": 3.0},
            },
        )
        response_usage: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500, speed="fast")
        )

        back: Final = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(
            response_usage.model_dump() if as_dict else response_usage
        )
        prompt_cost, completion_cost = litellm.cost_per_token(
            model="fast-speed-roundtrip-model", custom_llm_provider="anthropic", usage_object=back
        )

        assert response_usage.model_dump()["speed"] == "fast"
        assert prompt_cost == pytest.approx(3.0 * 1000 * 1e-6)
        assert completion_cost == pytest.approx(3.0 * 500 * 2e-6)

    @pytest.mark.parametrize("speed", ["standard", 2.0])
    def test_transform_usage_passes_other_speed_values_through_unchanged(self, speed: str | float):
        response_usage: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, speed=speed)
        )

        assert response_usage.model_dump()["speed"] == speed

    @pytest.mark.parametrize("speed_field", [{}, {"speed": None}], ids=["absent", "none"])
    def test_transform_usage_without_speed_adds_no_speed_key(self, speed_field: dict[str, None]):
        response_usage: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, **speed_field)
        )

        assert "speed" not in response_usage.model_dump()

    def test_transform_usage_preserves_input_modality_tokens(self):
        """Regression: the bridge dropped image and video input tokens.

        Vertex reports prompt tokens split by modality, so a Live session that sends
        camera frames arrives with image_tokens set. InputTokensDetails declared only
        audio/cached/text, so those tokens were folded into text and lost their
        attribution, and any per-modality rate could never apply to them.
        """
        usage = Usage(
            prompt_tokens=300,
            completion_tokens=10,
            total_tokens=310,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                text_tokens=20, audio_tokens=80, image_tokens=150, video_tokens=50, cached_tokens=0
            ),
            completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=10),
        )

        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=usage
        )
        details = response_usage.input_tokens_details
        assert details is not None
        assert getattr(details, "image_tokens", None) == 150
        assert getattr(details, "video_tokens", None) == 50
        assert getattr(details, "audio_tokens", None) == 80

        from litellm.responses.utils import ResponseAPILoggingUtils

        back = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response_usage.model_dump())
        assert back.prompt_tokens_details.image_tokens == 150
        assert back.prompt_tokens_details.video_tokens == 50

    def test_transform_usage_with_reasoning_tokens_gemini(self):
        """Test that reasoning_tokens from Gemini are properly transformed to output_tokens_details"""
        # Setup: Simulate Gemini usage with thoughtsTokenCount
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=100,
            total_tokens=110,
            completion_tokens_details=CompletionTokensDetailsWrapper(
                reasoning_tokens=50,  # From Gemini thoughtsTokenCount
                text_tokens=50,
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-2.0-flash",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        # Execute
        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        # Assert
        assert response_usage.output_tokens == 100
        assert response_usage.output_tokens_details is not None
        assert response_usage.output_tokens_details.reasoning_tokens == 50
        assert response_usage.output_tokens_details.text_tokens == 50

    def test_transform_usage_with_cached_and_reasoning_tokens(self):
        """Test transformation with both cached tokens (input) and reasoning tokens (output)"""
        # Setup: Combined Anthropic cached tokens and Gemini reasoning tokens
        usage = Usage(
            prompt_tokens=13,
            completion_tokens=100,
            total_tokens=113,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=5,  # Anthropic cache_read_input_tokens
                text_tokens=8,
            ),
            completion_tokens_details=CompletionTokensDetailsWrapper(
                reasoning_tokens=50,  # Gemini thoughtsTokenCount
                text_tokens=50,
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-sonnet-4",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        # Execute
        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        # Assert
        assert response_usage.input_tokens == 13
        assert response_usage.output_tokens == 100
        assert response_usage.total_tokens == 113

        # Verify input_tokens_details
        assert response_usage.input_tokens_details is not None
        assert response_usage.input_tokens_details.cached_tokens == 5
        assert response_usage.input_tokens_details.text_tokens == 8

        # Verify output_tokens_details
        assert response_usage.output_tokens_details is not None
        assert response_usage.output_tokens_details.reasoning_tokens == 50
        assert response_usage.output_tokens_details.text_tokens == 50

    def test_transform_usage_with_zero_cached_tokens(self):
        """Test that cached_tokens=0 is properly handled (no cached tokens used)"""
        # Setup: Usage with cached_tokens=0 (no cache hit)
        usage = Usage(
            prompt_tokens=9,
            completion_tokens=27,
            total_tokens=36,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=0,  # No cache hit
                text_tokens=9,
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-sonnet-4",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        # Execute
        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        # Assert: Should still include cached_tokens=0 in input_tokens_details
        assert response_usage.input_tokens_details is not None
        assert response_usage.input_tokens_details.cached_tokens == 0
        assert response_usage.input_tokens_details.text_tokens == 9

    def test_transform_usage_without_details(self):
        """Test transformation when prompt_tokens_details and completion_tokens_details are None"""
        # Setup: Usage without details (basic usage only)
        usage = Usage(
            prompt_tokens=9,
            completion_tokens=27,
            total_tokens=36,
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gpt-4o",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        # Execute
        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        # Assert: Basic usage should still be transformed, but details should be None
        assert response_usage.input_tokens == 9
        assert response_usage.output_tokens == 27
        assert response_usage.total_tokens == 36
        assert response_usage.input_tokens_details is None
        assert response_usage.output_tokens_details is None

    def test_transform_usage_with_image_tokens(self):
        """Test that image_tokens from Vertex AI/Gemini are properly transformed to output_tokens_details"""
        # Setup: Simulate Vertex AI/Gemini usage with image_tokens in completion_tokens_details
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=150,
            total_tokens=160,
            completion_tokens_details=CompletionTokensDetailsWrapper(
                reasoning_tokens=0,
                text_tokens=50,
                image_tokens=100,  # From Vertex AI candidatesTokensDetails with modality="IMAGE"
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-2.0-flash",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Here is the generated image.", role="assistant"),
                )
            ],
        )

        # Execute
        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        # Assert
        assert response_usage.output_tokens == 150
        assert response_usage.output_tokens_details is not None
        assert response_usage.output_tokens_details.reasoning_tokens == 0
        assert response_usage.output_tokens_details.text_tokens == 50
        assert response_usage.output_tokens_details.image_tokens == 100

    def test_reasoning_tokens_fall_back_to_zero_when_absent(self):
        # The OpenAI SDK's ResponseUsage requires output_tokens_details.reasoning_tokens
        # as an int, so an absent count degrades to 0 on the responses wire instead of
        # dropping output_tokens_details and breaking SDK clients.
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=50,
            total_tokens=60,
            completion_tokens_details=CompletionTokensDetailsWrapper(
                text_tokens=50,
                # reasoning_tokens intentionally absent -> None
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-haiku-4-5",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        assert response_usage.output_tokens_details is not None
        assert response_usage.output_tokens_details.reasoning_tokens == 0
        assert response_usage.output_tokens_details.text_tokens == 50

    def test_reasoning_tokens_preserved_when_thinking_occurred(self):
        # Regression: reasoning_tokens must survive the chat->responses translation
        # when the provider actually did thinking.
        usage = Usage(
            prompt_tokens=100,
            completion_tokens=612,
            total_tokens=712,
            completion_tokens_details=CompletionTokensDetailsWrapper(
                reasoning_tokens=512,
                text_tokens=100,
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="claude-haiku-4-5",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        assert response_usage.output_tokens_details is not None
        assert response_usage.output_tokens_details.reasoning_tokens == 512

    def test_reasoning_tokens_explicit_zero_preserved(self):
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=50,
            total_tokens=60,
            completion_tokens_details=CompletionTokensDetailsWrapper(
                reasoning_tokens=0,
                text_tokens=50,
            ),
        )

        chat_completion_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gpt-5.6",
            object="chat.completion",
            usage=usage,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello!", role="assistant"),
                )
            ],
        )

        response_usage = LiteLLMCompletionResponsesConfig.transform_chat_completion_usage_to_responses_usage(
            chat_completion_response=chat_completion_response
        )

        assert response_usage.output_tokens_details is not None
        assert response_usage.output_tokens_details.reasoning_tokens == 0


class TestStreamingIDConsistency:
    """Test cases for consistent IDs across streaming events (issue #14962)"""

    def test_streaming_iterator_uses_consistent_item_ids(self):
        """
        Test that all streaming events use the same item_id throughout the stream.
        This fixes the issue where text-start, text-delta, and text-end events
        had different IDs, breaking SDK text accumulation.

        Reproduces: https://github.com/BerriAI/litellm/issues/14962
        """
        from unittest.mock import Mock

        import litellm
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        # Create a mock stream wrapper
        mock_stream_wrapper = Mock(spec=litellm.CustomStreamWrapper)
        mock_logging_obj = Mock()
        mock_stream_wrapper.logging_obj = mock_logging_obj

        # Create the streaming iterator
        iterator = LiteLLMCompletionStreamingIterator(
            model="gemini/gemini-2.5-flash-lite",
            litellm_custom_stream_wrapper=mock_stream_wrapper,
            request_input="Say Hello World",
            responses_api_request={},
            custom_llm_provider="gemini",
        )

        # Simulate streaming chunks with different IDs (as Gemini does)
        chunk1 = ModelResponseStream(
            id="chatcmpl-first-id",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="Hello", role="assistant"),
                    finish_reason=None,
                )
            ],
            created=1234567890,
            model="gemini-2.5-flash-lite",
            object="chat.completion.chunk",
        )

        chunk2 = ModelResponseStream(
            id="chatcmpl-second-id",  # Different ID from chunk1
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=" World", role=None),
                    finish_reason=None,
                )
            ],
            created=1234567890,
            model="gemini-2.5-flash-lite",
            object="chat.completion.chunk",
        )

        chunk3 = ModelResponseStream(
            id="chatcmpl-third-id",  # Different ID from chunk1 and chunk2
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="", role=None),
                    finish_reason="stop",
                )
            ],
            created=1234567890,
            model="gemini-2.5-flash-lite",
            object="chat.completion.chunk",
        )

        # Transform chunks to response API events
        event1 = iterator._transform_chat_completion_chunk_to_response_api_chunk(chunk1)
        event2 = iterator._transform_chat_completion_chunk_to_response_api_chunk(chunk2)
        iterator._transform_chat_completion_chunk_to_response_api_chunk(chunk3)

        # Assert: All events should use the same item_id (from the first chunk)
        assert event1 is not None, "First event should not be None"
        assert event2 is not None, "Second event should not be None"

        # Extract item_ids from events
        item_id_1 = getattr(event1, "item_id", None)
        item_id_2 = getattr(event2, "item_id", None)

        assert item_id_1 is not None, "First event should have an item_id"
        assert item_id_2 is not None, "Second event should have an item_id"

        # The critical assertion: IDs should match across all events
        assert item_id_1 == item_id_2, (
            f"Item IDs should be consistent across streaming events. "
            f"Got {item_id_1} and {item_id_2}. "
            f"This breaks SDK text accumulation (issue #14962)."
        )

        # Verify the cached ID is set and matches
        assert iterator._cached_item_id is not None, "Iterator should cache the item_id"
        assert iterator._cached_item_id == item_id_1, "Cached ID should match event IDs"
        assert iterator._cached_item_id.startswith("msg_"), (
            "Message item IDs must use the Responses API msg_ prefix (issue #27333)"
        )

    def test_streaming_iterator_initial_events_use_cached_id(self):
        """
        Test that initial events (output_item_added, content_part_added) also use the cached ID.
        """
        from unittest.mock import Mock

        import litellm
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        # Create a mock stream wrapper
        mock_stream_wrapper = Mock(spec=litellm.CustomStreamWrapper)
        mock_logging_obj = Mock()
        mock_stream_wrapper.logging_obj = mock_logging_obj

        # Create the streaming iterator
        iterator = LiteLLMCompletionStreamingIterator(
            model="gemini/gemini-2.5-flash-lite",
            litellm_custom_stream_wrapper=mock_stream_wrapper,
            request_input="Test",
            responses_api_request={},
        )

        # Create initial events
        output_item_event = iterator.create_output_item_added_event()
        content_part_event = iterator.create_content_part_added_event()

        # Extract IDs
        output_item_id = getattr(output_item_event.item, "id", None)
        content_part_id = getattr(content_part_event, "item_id", None)

        # Assert: Both should use the same cached ID
        assert output_item_id is not None, "Output item should have an ID"
        assert content_part_id is not None, "Content part should have an item_id"
        assert output_item_id == content_part_id, (
            f"Initial events should use consistent IDs. "
            f"Got output_item_id={output_item_id}, content_part_id={content_part_id}"
        )

        # Verify it matches the cached ID
        assert iterator._cached_item_id is not None
        assert iterator._cached_item_id == output_item_id

    def test_streaming_iterator_done_events_use_cached_id(self):
        """
        Test that done events (output_text_done, content_part_done, output_item_done) use the cached ID.
        """
        from unittest.mock import Mock

        import litellm
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )
        from litellm.types.utils import Choices, Message, ModelResponse

        # Create a mock stream wrapper
        mock_stream_wrapper = Mock(spec=litellm.CustomStreamWrapper)
        mock_logging_obj = Mock()
        mock_stream_wrapper.logging_obj = mock_logging_obj
        mock_logging_obj.response_cost_calculator = Mock(return_value=0.001)

        # Create the streaming iterator
        iterator = LiteLLMCompletionStreamingIterator(
            model="gemini/gemini-2.5-flash-lite",
            litellm_custom_stream_wrapper=mock_stream_wrapper,
            request_input="Test",
            responses_api_request={},
        )

        # Set up a complete model response
        complete_response = ModelResponse(
            id="test-response-id",
            created=1234567890,
            model="gemini-2.5-flash-lite",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello World", role="assistant"),
                )
            ],
        )
        iterator.litellm_model_response = complete_response

        # Create done events
        text_done_event = iterator.create_output_text_done_event(complete_response)
        content_done_event = iterator.create_output_content_part_done_event(complete_response)
        item_done_event = iterator.create_output_item_done_event(complete_response)

        # Extract IDs
        text_done_id = getattr(text_done_event, "item_id", None)
        content_done_id = getattr(content_done_event, "item_id", None)
        item_done_id = getattr(item_done_event.item, "id", None)

        # Assert: All done events should use the same cached ID
        assert text_done_id is not None, "Text done event should have an item_id"
        assert content_done_id is not None, "Content done event should have an item_id"
        assert item_done_id is not None, "Item done event should have an id"

        assert text_done_id == content_done_id == item_done_id, (
            f"All done events should use consistent IDs. "
            f"Got text_done={text_done_id}, content_done={content_done_id}, item_done={item_done_id}"
        )

        # Verify it matches the cached ID
        assert iterator._cached_item_id is not None
        assert iterator._cached_item_id == text_done_id

    def test_parallel_tool_calls_merged_into_single_assistant_message(self):
        """
        Regression test: multi-turn parallel tool calls via the Responses API must
        produce a single assistant message with all tool_calls, not one assistant
        message per function_call item.

        When the model responds with two parallel tool calls (e.g. get_weather for
        SF and NYC), the next Responses API request includes two consecutive
        function_call items followed by two function_call_output items.

        Without the fix each function_call becomes its own assistant message,
        producing back-to-back assistant messages that Anthropic/Vertex AI rejects:
        "tool_use ids were found without tool_result blocks immediately after".
        """
        input_items = [
            {"type": "message", "role": "user", "content": "Weather in SF and NYC?"},
            # Two parallel tool calls from the previous assistant response
            {
                "type": "function_call",
                "call_id": "toolu_01",
                "name": "get_weather",
                "arguments": '{"city": "SF"}',
            },
            {
                "type": "function_call",
                "call_id": "toolu_02",
                "name": "get_weather",
                "arguments": '{"city": "NYC"}',
            },
            # Tool results
            {"type": "function_call_output", "call_id": "toolu_01", "output": "72°F"},
            {"type": "function_call_output", "call_id": "toolu_02", "output": "55°F"},
        ]

        messages = LiteLLMCompletionResponsesConfig._transform_response_input_param_to_chat_completion_message(
            input=input_items
        )

        roles = [m.get("role") if isinstance(m, dict) else getattr(m, "role", None) for m in messages]

        # Must not have two consecutive assistant messages
        for i in range(len(roles) - 1):
            assert not (roles[i] == "assistant" and roles[i + 1] == "assistant"), (
                f"Consecutive assistant messages at indices {i} and {i + 1}: {roles}"
            )

        # The single assistant message must contain BOTH tool_calls
        assistant_messages = [
            m for m in messages if (m.get("role") if isinstance(m, dict) else getattr(m, "role", None)) == "assistant"
        ]
        assert len(assistant_messages) == 1, f"Expected 1 assistant message, got {len(assistant_messages)}"

        assistant_msg = assistant_messages[0]
        tool_calls = (
            assistant_msg.get("tool_calls")
            if isinstance(assistant_msg, dict)
            else getattr(assistant_msg, "tool_calls", None)
        )
        assert tool_calls is not None and len(tool_calls) == 2, (
            f"Expected 2 tool_calls in the merged assistant message, got: {tool_calls}"
        )

        call_ids = [(tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)) for tc in tool_calls]
        assert "toolu_01" in call_ids, f"toolu_01 missing from tool_calls: {call_ids}"
        assert "toolu_02" in call_ids, f"toolu_02 missing from tool_calls: {call_ids}"

        # Both tool messages must be present
        tool_messages = [
            m for m in messages if (m.get("role") if isinstance(m, dict) else getattr(m, "role", None)) == "tool"
        ]
        assert len(tool_messages) == 2, f"Expected 2 tool messages, got {len(tool_messages)}"

    def test_single_tool_call_still_works_after_merge_fix(self):
        """
        Ensure the parallel-tool-call merging fix does not break the existing
        single-tool-call path.
        """
        input_items = [
            {"type": "message", "role": "user", "content": "Weather in SF?"},
            {
                "type": "function_call",
                "call_id": "toolu_01",
                "name": "get_weather",
                "arguments": '{"city": "SF"}',
            },
            {"type": "function_call_output", "call_id": "toolu_01", "output": "72°F"},
        ]

        messages = LiteLLMCompletionResponsesConfig._transform_response_input_param_to_chat_completion_message(
            input=input_items
        )

        roles = [m.get("role") if isinstance(m, dict) else getattr(m, "role", None) for m in messages]

        assert "user" in roles
        assert "assistant" in roles
        assert "tool" in roles

        assistant_messages = [
            m for m in messages if (m.get("role") if isinstance(m, dict) else getattr(m, "role", None)) == "assistant"
        ]
        assert len(assistant_messages) == 1

        tool_calls = (
            assistant_messages[0].get("tool_calls")
            if isinstance(assistant_messages[0], dict)
            else getattr(assistant_messages[0], "tool_calls", None)
        )
        assert tool_calls is not None and len(tool_calls) == 1


class TestCompletedResponseLatchedOnStreamEnd:
    """Regression: LiteLLMCompletionStreamingIterator (the Chat Completions
    bridge path) never set ``self.completed_response`` because it overrides
    __anext__ and bypasses the base class's _process_chunk where that
    attribute is normally latched. FallbackResponsesStreamWrapper reads
    ``completed_response`` via getattr to record container ownership; when
    it stays None the proxy logs a "Container ownership recording skipped"
    warning and follow-up /v1/containers/<id>/files calls 403 for non-admin
    keys. Codex CLI's apply_patch tool also surfaces as "aborted" because
    the terminal response.completed event never propagates correctly."""

    def _make_iterator_with_stop(self, model_response):
        """Build a LiteLLMCompletionStreamingIterator whose underlying
        CustomStreamWrapper raises StopAsyncIteration immediately (simulating
        a stream that already delivered all content chunks)."""
        from unittest.mock import Mock

        import litellm
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        mock_wrapper = Mock(spec=litellm.CustomStreamWrapper)
        mock_wrapper.logging_obj = Mock()
        mock_wrapper.logging_obj.response_cost_calculator = Mock(return_value=0.0)
        mock_wrapper.__aiter__ = Mock(return_value=mock_wrapper)
        mock_wrapper.__anext__ = Mock(side_effect=StopAsyncIteration)

        iterator = LiteLLMCompletionStreamingIterator(
            model="deepseek/deepseek-chat",
            litellm_custom_stream_wrapper=mock_wrapper,
            request_input="test",
            responses_api_request={},
        )
        iterator.litellm_model_response = model_response
        return iterator

    def test_completed_response_set_after_common_done_event_logic(self):
        """common_done_event_logic builds a ResponseCompletedEvent and must
        latch it onto self.completed_response so downstream wrappers can
        read it. Before the fix the event was returned but
        completed_response stayed None."""
        from litellm.types.utils import Choices, Message, ModelResponse

        complete_response = ModelResponse(
            id="resp_test",
            created=1234567890,
            model="deepseek-chat",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="hello", role="assistant"),
                )
            ],
        )
        iterator = self._make_iterator_with_stop(complete_response)

        import asyncio

        async def drain():
            results = []
            try:
                async for chunk in iterator:
                    results.append(chunk)
            except StopAsyncIteration:
                pass
            return results

        results = asyncio.run(drain())
        assert len(results) > 0
        assert iterator.completed_response is not None, (
            "LiteLLMCompletionStreamingIterator.completed_response is still None "
            "after common_done_event_logic ran — downstream wrappers and the "
            "proxy container-ownership hook will see no terminal event"
        )
        assert iterator.completed_response.type == "response.completed"


class TestEnsureOutputItemContentPartAdded:
    """Test that _ensure_output_item_for_chunk emits content_part.added after
    output_item.added for message items."""

    def _make_iterator(self):
        """Create a minimal LiteLLMCompletionStreamingIterator for testing."""
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        iterator = LiteLLMCompletionStreamingIterator.__new__(LiteLLMCompletionStreamingIterator)
        iterator.sent_output_item_added_event = False
        iterator.sent_message_item_added_event = False
        iterator.sent_content_part_added_event = False
        iterator._sequence_number = 0
        iterator._cached_item_id = None
        iterator._cached_reasoning_item_id = None
        iterator._reasoning_active = False
        iterator._pending_response_events = []
        iterator._pending_tool_events = []
        iterator._annotations_awaiting_message = ()
        iterator._compaction_summary = None
        iterator._tool_output_index_by_call_id = {}
        iterator._tool_args_by_call_id = {}
        iterator._tool_item_id_by_call_id = {}
        iterator._tool_call_id_by_index = {}
        iterator._ambiguous_tool_call_indexes = set()
        iterator._next_output_index = 0
        iterator._message_output_index = None
        iterator._reasoning_output_index = None
        iterator._final_tool_events_queued = False
        iterator._custom_tool_names = set()
        iterator.responses_api_request = {}
        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(None)
        iterator._web_search_calls = {}
        iterator._queued_web_search_call_ids = set()
        iterator._tool_search = tool_search_routing(None)
        iterator._tool_search_executions = MappingProxyType({})
        iterator.tool_call_provider_fields = False
        return iterator

    def _make_text_chunk(self):
        """Create a mock ModelResponseStream with a text delta."""
        from unittest.mock import MagicMock

        chunk = MagicMock()
        delta = MagicMock()
        delta.reasoning_content = None
        delta.tool_calls = None
        chunk.choices = [MagicMock(delta=delta)]
        return chunk

    def _make_reasoning_chunk(self):
        """Create a mock ModelResponseStream with a reasoning delta."""
        from unittest.mock import MagicMock

        chunk = MagicMock()
        delta = MagicMock()
        delta.reasoning_content = "thinking..."
        delta.tool_calls = None
        chunk.choices = [MagicMock(delta=delta)]
        return chunk

    def test_message_item_emits_content_part_added(self):
        """content_part.added must follow output_item.added for message items."""
        from litellm.types.llms.openai import (
            ContentPartAddedEvent,
            OutputItemAddedEvent,
            ResponsesAPIStreamEvents,
        )

        iterator = self._make_iterator()
        chunk = self._make_text_chunk()

        iterator._ensure_output_item_for_chunk(chunk)

        events = iterator._pending_response_events
        assert len(events) == 2
        assert isinstance(events[0], OutputItemAddedEvent)
        assert events[0].type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
        assert isinstance(events[1], ContentPartAddedEvent)
        assert events[1].type == ResponsesAPIStreamEvents.CONTENT_PART_ADDED
        assert events[1].part.type == "output_text"
        assert iterator.sent_content_part_added_event is True

    def test_streaming_namespace_tool_calls_restore_responses_namespace(self):
        """Flattened chat-completion namespace tool calls must stream back as
        Responses function calls with name + namespace split."""
        iterator = self._make_iterator()
        iterator.responses_api_request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "collaboration",
                    "tools": [
                        {
                            "type": "function",
                            "name": "spawn_agent",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                }
            ]
        }

        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            iterator.responses_api_request.get("tools")
        )

        iterator._queue_tool_call_delta_events(
            [
                {
                    "index": 0,
                    "id": "call_1",
                    "function": {
                        "name": "collaboration__spawn_agent",
                        "arguments": '{"task_name":"input_test"}',
                    },
                }
            ]
        )

        added = iterator._pending_tool_events[0]
        assert added.item.name == "spawn_agent"
        assert added.item.namespace == "collaboration"

    def test_streaming_nested_custom_tool_call_comes_back_as_custom_tool_call(self):
        from litellm.responses.litellm_completion_transformation.custom_tools import extract_custom_tool_names

        iterator = self._make_iterator()
        iterator.responses_api_request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "functions",
                    "tools": [
                        {
                            "type": "custom",
                            "name": "exec",
                            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
                        }
                    ],
                }
            ]
        }
        iterator._custom_tool_names = extract_custom_tool_names(iterator.responses_api_request.get("tools"))
        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            iterator.responses_api_request.get("tools")
        )

        iterator._queue_tool_call_delta_events(
            [{"index": 0, "id": "call_exec", "function": {"name": "exec", "arguments": '{"content":"ls"}'}}]
        )
        iterator._queue_final_tool_call_done_events(
            ModelResponse(
                id="chatcmpl-exec",
                created=1,
                model="us.openai.gpt-5.6",
                object="chat.completion",
                choices=[
                    Choices(
                        finish_reason="tool_calls",
                        index=0,
                        message=Message(
                            content=None,
                            role="assistant",
                            tool_calls=[
                                ChatCompletionMessageToolCall(
                                    id="call_exec",
                                    type="function",
                                    function=Function(name="exec", arguments='{"content":"ls"}'),
                                )
                            ],
                        ),
                    )
                ],
            )
        )

        added = iterator._pending_tool_events[0]
        assert added.item.type == "custom_tool_call"
        assert added.item.name == "exec"
        done = iterator._pending_tool_events[-1]
        assert done.item.type == "custom_tool_call"
        assert done.item.input == "ls"

    def test_streaming_namespaced_function_sharing_a_nested_custom_short_name_stays_a_function_call(self):
        from litellm.responses.litellm_completion_transformation.custom_tools import extract_custom_tool_names

        iterator = self._make_iterator()
        iterator.responses_api_request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "alpha",
                    "tools": [
                        {
                            "type": "custom",
                            "name": "run",
                            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
                        }
                    ],
                },
                {
                    "type": "namespace",
                    "name": "beta",
                    "tools": [
                        {
                            "type": "function",
                            "name": "run",
                            "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}},
                        }
                    ],
                },
            ]
        }
        iterator._custom_tool_names = extract_custom_tool_names(iterator.responses_api_request.get("tools"))
        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            iterator.responses_api_request.get("tools")
        )
        function_call = {"id": "call_fn", "function": {"name": "beta__run", "arguments": '{"job_id":"42"}'}}
        custom_call = {"id": "call_custom", "function": {"name": "run", "arguments": '{"content":"echo hi"}'}}

        iterator._queue_tool_call_delta_events([{"index": 0, **function_call}, {"index": 1, **custom_call}])
        iterator._queue_final_tool_call_done_events(
            ModelResponse(
                id="chatcmpl-run",
                created=1,
                model="us.openai.gpt-5.6",
                object="chat.completion",
                choices=[
                    Choices(
                        finish_reason="tool_calls",
                        index=0,
                        message=Message(
                            content=None,
                            role="assistant",
                            tool_calls=[
                                ChatCompletionMessageToolCall(
                                    id=call["id"], type="function", function=Function(**call["function"])
                                )
                                for call in (function_call, custom_call)
                            ],
                        ),
                    )
                ],
            )
        )

        items = [
            event.item
            for event in iterator._pending_tool_events
            if event.type in ("response.output_item.added", "response.output_item.done")
        ]
        function_items = [item for item in items if item.call_id == "call_fn"]
        custom_items = [item for item in items if item.call_id == "call_custom"]
        assert len(function_items) == 2 and len(custom_items) == 2
        assert all(
            (item.type, item.name, item.namespace) == ("function_call", "run", "beta") for item in function_items
        )
        assert function_items[-1].arguments == '{"job_id":"42"}'
        assert all(item.type == "custom_tool_call" and item.name == "run" for item in custom_items)
        assert all(getattr(item, "namespace", None) is None for item in custom_items)
        assert custom_items[-1].input == "echo hi"

    def test_streaming_unqualified_namespace_tool_calls_restore_namespace(self):
        """A unique nested tool name without the namespace still maps back."""
        iterator = self._make_iterator()
        iterator.responses_api_request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "collaboration",
                    "tools": [
                        {
                            "type": "function",
                            "name": "wait_agent",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                }
            ]
        }

        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            iterator.responses_api_request.get("tools")
        )

        iterator._queue_tool_call_delta_events(
            [
                {
                    "index": 0,
                    "id": "call_1",
                    "function": {
                        "name": "wait_agent",
                        "arguments": "{}",
                    },
                }
            ]
        )

        added = iterator._pending_tool_events[0]
        assert added.item.name == "wait_agent"
        assert added.item.namespace == "collaboration"

    def test_streaming_flat_namespace_tool_call_keeps_flat_name(self):
        iterator = self._make_iterator()
        iterator.responses_api_request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "mcp__node_repl",
                    "description": "Run JavaScript",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                    },
                }
            ]
        }

        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            iterator.responses_api_request.get("tools")
        )

        iterator._queue_tool_call_delta_events(
            [
                {
                    "index": 0,
                    "id": "call_1",
                    "function": {
                        "name": "mcp__node_repl",
                        "arguments": '{"code":"1+1"}',
                    },
                }
            ]
        )

        chat_completion_response = ModelResponse(
            id="chatcmpl-test",
            created=1234567890,
            model="gemini-3.1-pro-preview-customtools",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_1",
                                type="function",
                                function=Function(
                                    name="mcp__node_repl",
                                    arguments='{"code":"1+1"}',
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        iterator._queue_final_tool_call_done_events(chat_completion_response)

        added = iterator._pending_tool_events[0]
        done = iterator._pending_tool_events[-1]
        assert added.item.name == "mcp__node_repl"
        assert getattr(added.item, "namespace", None) is None
        assert done.item.name == "mcp__node_repl"
        assert getattr(done.item, "namespace", None) is None

    def test_streaming_final_only_namespace_tool_call_restores_namespace(self):
        from unittest.mock import MagicMock

        iterator = self._make_iterator()
        iterator.responses_api_request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "collaboration",
                    "tools": [
                        {
                            "type": "function",
                            "name": "spawn_agent",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                }
            ]
        }
        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            iterator.responses_api_request.get("tools")
        )

        message = MagicMock()
        message.tool_calls = [
            {
                "id": "call_1",
                "function": {
                    "name": "collaboration__spawn_agent",
                    "arguments": '{"message":"hello world"}',
                },
            }
        ]
        complete_response = MagicMock()
        complete_response.choices = [MagicMock(message=message)]

        iterator._queue_final_tool_call_done_events(complete_response)

        added = iterator._pending_tool_events[0]
        delta_events = iterator._pending_tool_events[1:-2]
        done = iterator._pending_tool_events[-1]
        assert added.item.name == "spawn_agent"
        assert added.item.namespace == "collaboration"
        assert "".join(event.delta for event in delta_events) == '{"message":"hello world"}'
        assert done.item.name == "spawn_agent"
        assert done.item.namespace == "collaboration"

    def test_streaming_tool_call_without_arguments_is_returned_as_an_empty_json_object(self):
        from litellm.types.utils import Choices, Message, ModelResponse

        iterator: Final = self._make_iterator()
        complete_response: Final = ModelResponse(
            choices=[
                Choices(
                    message=Message(
                        content=None,
                        tool_calls=[
                            {"id": "call_1", "type": "function", "function": {"name": "list_files", "arguments": ""}}
                        ],
                    )
                )
            ]
        )

        iterator._queue_final_tool_call_done_events(complete_response)

        arguments_done: Final = iterator._pending_tool_events[-2]
        item_done: Final = iterator._pending_tool_events[-1]
        assert arguments_done.type == "response.function_call_arguments.done"
        assert json.loads(arguments_done.arguments) == {}
        assert json.loads(item_done.item.arguments) == {}

    def test_streaming_final_only_tool_call_keeps_its_provider_specific_fields(self):
        from litellm.types.utils import Choices, Message, ModelResponse

        iterator = self._make_iterator()
        iterator.tool_call_provider_fields = True
        provider_specific_fields = {"thought_signature": "sig-" + "x" * 512}
        complete_response = ModelResponse(
            choices=[
                Choices(
                    message=Message(
                        content=None,
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                                "provider_specific_fields": provider_specific_fields,
                            }
                        ],
                    )
                )
            ]
        )

        iterator._queue_final_tool_call_done_events(complete_response)

        done = iterator._pending_tool_events[-1]
        assert done.type == "response.output_item.done"
        assert done.item.provider_specific_fields == provider_specific_fields

    def test_streaming_top_level_function_collision_stays_unnamespaced(self):
        iterator = self._make_iterator()
        iterator.responses_api_request = {
            "tools": [
                {"type": "function", "name": "run", "parameters": {"type": "object"}},
                {
                    "type": "namespace",
                    "name": "admin",
                    "tools": [
                        {
                            "type": "function",
                            "name": "run",
                            "parameters": {"type": "object"},
                        }
                    ],
                },
            ]
        }

        iterator._namespace_tool_names = LiteLLMCompletionResponsesConfig.namespace_tool_name_map(
            iterator.responses_api_request.get("tools")
        )

        iterator._queue_tool_call_delta_events(
            [
                {
                    "index": 0,
                    "id": "call_top_level",
                    "function": {"name": "run", "arguments": "{}"},
                }
            ]
        )

        added = iterator._pending_tool_events[0]
        assert added.item.name == "run"
        assert getattr(added.item, "namespace", None) is None

    def test_streaming_namespace_map_is_built_once(self):
        from unittest.mock import MagicMock, patch

        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        mock_stream_wrapper = MagicMock()
        mock_stream_wrapper.logging_obj = MagicMock()
        request = {
            "tools": [
                {
                    "type": "namespace",
                    "name": "admin",
                    "tools": [
                        {
                            "type": "function",
                            "name": "run",
                            "parameters": {"type": "object"},
                        }
                    ],
                }
            ]
        }

        with patch.object(
            LiteLLMCompletionResponsesConfig,
            "namespace_tool_name_map",
            wraps=LiteLLMCompletionResponsesConfig.namespace_tool_name_map,
        ) as namespace_map:
            iterator = LiteLLMCompletionStreamingIterator(
                model="test-model",
                litellm_custom_stream_wrapper=mock_stream_wrapper,
                request_input="test",
                responses_api_request=request,
            )
            iterator._responses_namespace_tool_call_fields("admin__run")
            iterator._responses_namespace_tool_call_fields("admin__run")

        namespace_map.assert_called_once()
        assert namespace_map.call_args.args[0] == tuple(request["tools"])

    def test_emit_terminal_event_uses_stream_finish_reason(self):
        """
        The terminal stream event type must track the assembled response
        status: finish_reason="content_filter" yields response.incomplete,
        finish_reason="stop" yields response.completed.
        """
        from unittest.mock import Mock

        import litellm
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )
        from litellm.types.llms.openai import ResponsesAPIStreamEvents

        mock_stream_wrapper = Mock(spec=litellm.CustomStreamWrapper)
        mock_stream_wrapper.logging_obj = Mock()

        iterator = LiteLLMCompletionStreamingIterator(
            model="anthropic/claude-sonnet-4-6",
            litellm_custom_stream_wrapper=mock_stream_wrapper,
            request_input="test",
            responses_api_request={},
            custom_llm_provider="anthropic",
        )

        def _response(finish_reason: str) -> ModelResponse:
            return ModelResponse(
                id="chatcmpl-test",
                created=1234567890,
                model="anthropic/claude-sonnet-4-6",
                object="chat.completion",
                choices=[
                    Choices(
                        finish_reason=finish_reason,
                        index=0,
                        message=Message(content="Partial answer", role="assistant"),
                    )
                ],
                usage=Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11),
            )

        incomplete_event = iterator._emit_terminal_response_event(_response("content_filter"))
        assert incomplete_event is not None
        assert incomplete_event.type == ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE
        assert incomplete_event.response.status == "incomplete"
        assert incomplete_event.response.output[0].status == "incomplete"

        completed_event = iterator._emit_terminal_response_event(_response("stop"))
        assert completed_event is not None
        assert completed_event.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
        assert completed_event.response.status == "completed"

    def test_reasoning_item_does_not_emit_content_part_added(self):
        """Reasoning items should not get a content_part.added event."""
        from litellm.types.llms.openai import OutputItemAddedEvent

        iterator = self._make_iterator()
        chunk = self._make_reasoning_chunk()

        iterator._ensure_output_item_for_chunk(chunk)

        events = iterator._pending_response_events
        assert len(events) == 1
        assert isinstance(events[0], OutputItemAddedEvent)
        assert iterator.sent_content_part_added_event is False

    def test_only_emits_once(self):
        """Calling _ensure_output_item_for_chunk twice should not duplicate events."""
        iterator = self._make_iterator()
        chunk = self._make_text_chunk()

        iterator._ensure_output_item_for_chunk(chunk)
        iterator._ensure_output_item_for_chunk(chunk)

        events = iterator._pending_response_events
        assert len(events) == 2


class TestCacheControlPreservation:
    def test_cache_control_preserved_in_content_transformation(self):
        """cache_control injected by AnthropicCacheControlHook must survive
        the Responses API -> Chat Completion content transformation."""
        content = [
            {
                "type": "text",
                "text": "hello",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        result = LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(content)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["cache_control"] == {"type": "ephemeral"}

    def test_content_without_cache_control_unaffected(self):
        """Content blocks that don't have cache_control should be unaffected."""
        content = [{"type": "text", "text": "hello"}]
        result = LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(content)
        assert isinstance(result, list)
        assert len(result) == 1
        assert "cache_control" not in result[0]

    def test_cache_control_preserved_in_input_item_transformation(self):
        """cache_control survives the full input-item -> messages transformation."""
        input_item = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "long context",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        messages = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
            input_item
        )
        assert len(messages) == 1
        msg_content = (
            messages[0].get("content") if isinstance(messages[0], dict) else getattr(messages[0], "content", None)
        )
        assert isinstance(msg_content, list)
        assert msg_content[0]["cache_control"] == {"type": "ephemeral"}

    def test_cache_control_preserved_for_input_file_block(self):
        content = [
            {
                "type": "input_file",
                "file_id": "file-abc123",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        result = LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(content)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["cache_control"] == {"type": "ephemeral"}

    def test_cache_control_preserved_for_input_image_block(self):
        content = [
            {
                "type": "input_image",
                "image_url": "https://example.com/img.png",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        result = LiteLLMCompletionResponsesConfig._transform_responses_api_content_to_chat_completion_content(content)
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["cache_control"] == {"type": "ephemeral"}


def test_function_call_tool_id_falls_back_to_unique_id_for_degenerate_call_id():
    """Bedrock Mantle returns a non-unique, index-based ``call_id`` (``call_0`` that
    resets every response) alongside a unique ``id`` (``fc_...``). For that degenerate
    form the converter must expose the unique ``id``; otherwise every tool call across
    an agent's turns collapses to the same id, the agent cannot correlate its tool
    results, and it loops re-issuing the same call. A normal (unique) ``call_id`` must
    be preserved, since it is the canonical Responses API correlation key. Regression
    for the bedrock-mantle gpt-5.5 non-streaming path."""
    from types import SimpleNamespace

    convert = LiteLLMCompletionResponsesConfig.convert_response_function_tool_call_to_chat_completion_tool_call

    mantle = SimpleNamespace(id="fc_unique_abc123", call_id="call_0", name="get_weather", arguments="{}")
    assert convert(mantle)["id"] == "fc_unique_abc123"

    openai = SimpleNamespace(id="fc_2", call_id="call_tokyo", name="get_weather", arguments="{}")
    assert convert(openai)["id"] == "call_tokyo"


_WEATHER_TOOL_USE: Final = {
    "type": "tool_use",
    "id": "toolu_01Weather",
    "name": "get_weather",
    "input": {"city": "Paris"},
}
_FETCHED_URL: Final = "https://example.com/"
_BLOCKED_URL: Final = "https://blocked.invalid/"
_ANTHROPIC_WEB_FETCH_TURN: Final[tuple[dict[str, object], ...]] = (
    {"type": "server_tool_use", "id": "srvtoolu_01Fetch", "name": "web_fetch", "input": {"url": _FETCHED_URL}},
    {
        "type": "web_fetch_tool_result",
        "tool_use_id": "srvtoolu_01Fetch",
        "content": {
            "type": "web_fetch_result",
            "url": _FETCHED_URL,
            "content": {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Example"}},
        },
    },
    {"type": "server_tool_use", "id": "srvtoolu_02Fetch", "name": "web_fetch", "input": {"url": _BLOCKED_URL}},
    {
        "type": "web_fetch_tool_result",
        "tool_use_id": "srvtoolu_02Fetch",
        "content": {"type": "web_fetch_tool_result_error", "error_code": "url_not_allowed"},
    },
    {"type": "text", "text": "The page is titled Example."},
    _WEATHER_TOOL_USE,
)


def _anthropic_turn_on_responses(content: Sequence[Mapping[str, object]]) -> ResponsesAPIResponse:
    from unittest.mock import MagicMock

    import httpx

    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    anthropic_response: Final = {
        "id": "msg_01Fetch",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": list(content),
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }
    raw_response: Final = MagicMock(spec=httpx.Response)
    raw_response.json.return_value = anthropic_response
    raw_response.status_code = 200
    raw_response.headers = {}
    chat_response: Final = AnthropicConfig().transform_parsed_response(
        completion_response=anthropic_response,
        raw_response=raw_response,
        model_response=ModelResponse(),
        json_mode=False,
        prefix_prompt=None,
    )
    return LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Use the web and check the weather in Paris.",
        responses_api_request={
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {"type": "web_fetch_20250910", "name": "web_fetch"},
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            ]
        },
        chat_completion_response=chat_response,
    )


def test_anthropic_web_fetch_is_a_hosted_open_page_call_on_responses() -> None:
    response: Final = _anthropic_turn_on_responses(_ANTHROPIC_WEB_FETCH_TURN)

    assert [
        (item.id, item.status, item.action.model_dump()) for item in response.output if item.type == "web_search_call"
    ] == [
        ("ws_srvtoolu_01Fetch", "completed", {"type": "open_page", "url": _FETCHED_URL}),
        ("ws_srvtoolu_02Fetch", "failed", {"type": "open_page", "url": _BLOCKED_URL}),
    ]
    assert [item.name for item in response.output if item.type == "function_call"] == ["get_weather"]


@pytest.mark.parametrize(
    ("server_tool_use", "expected_action"),
    [
        (
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01Pending",
                "name": "web_fetch",
                "input": {"url": _FETCHED_URL},
            },
            {"type": "open_page", "url": _FETCHED_URL},
        ),
        (
            {"type": "server_tool_use", "id": "srvtoolu_01Pending", "name": "web_search", "input": {"query": "python"}},
            {"type": "search", "query": "python"},
        ),
    ],
)
def test_anthropic_server_web_call_without_a_result_is_an_in_progress_hosted_call_on_responses(
    server_tool_use: Mapping[str, object], expected_action: Mapping[str, object]
) -> None:
    response: Final = _anthropic_turn_on_responses((server_tool_use, _WEATHER_TOOL_USE))

    web_calls: Final = [item for item in response.output if item.type == "web_search_call"]
    assert [(item.id, item.status) for item in web_calls] == [("ws_srvtoolu_01Pending", "in_progress")]
    assert expected_action.items() <= web_calls[0].action.model_dump().items()
    assert [item.name for item in response.output if item.type == "function_call"] == ["get_weather"]


def test_anthropic_code_execution_is_never_a_client_function_call_on_responses() -> None:
    response: Final = _anthropic_turn_on_responses(
        (
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01Bash",
                "name": "bash_code_execution",
                "input": {"command": "ls"},
            },
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01Bash",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "notes.txt\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_02Edit",
                "name": "text_editor_code_execution",
                "input": {"command": "view", "path": "notes.txt"},
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_03Bash",
                "name": "bash_code_execution",
                "input": {"command": "pwd"},
            },
            _WEATHER_TOOL_USE,
        )
    )

    assert [(item.type, getattr(item, "call_id", item.id)) for item in response.output if item.type != "message"] == [
        ("code_interpreter_call", "srvtoolu_01Bash"),
        ("function_call", "toolu_01Weather"),
    ]


class TestHostedWebSearchReplay:
    def test_emitted_hosted_search_output_round_trips_with_client_tool_result(self) -> None:
        search_result: Final = {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_round_trip_search",
            "content": [{"type": "web_search_result", "url": "https://example.com/forecast"}],
        }
        search: Final = build_web_search_call(
            tool_id="srvtoolu_round_trip_search", tool_input={"query": "Paris forecast"}, result=search_result
        )
        message: Final = Message(
            role="assistant",
            content="I found a forecast source.",
            tool_calls=[
                ChatCompletionMessageToolCall(
                    id="srvtoolu_round_trip_search",
                    type="function",
                    function=Function(name="web_search", arguments='{"query":"Paris forecast"}'),
                ),
                ChatCompletionMessageToolCall(
                    id="call_round_trip_weather",
                    type="function",
                    function=Function(name="get_weather", arguments='{"city":"Paris"}'),
                ),
            ],
            provider_specific_fields={"web_search_calls": [search], "web_search_results": [search_result]},
        )
        response: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            request_input="Find a forecast source and check the weather in Paris.",
            responses_api_request={
                "tools": [
                    {"type": "web_search"},
                    {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
                ]
            },
            chat_completion_response=_bridged_chat_completion_response(
                choices=[Choices(index=0, finish_reason="tool_calls", message=message)]
            ),
        )
        assert [item for item in response.output if item.type == "web_search_call"] == [search]
        assert [item.call_id for item in response.output if item.type == "function_call"] == ["call_round_trip_weather"]
        history: Final = [
            {"role": "user", "content": "Find a forecast source and check the weather in Paris."},
            *(item.model_dump(exclude_none=True) for item in response.output),
            {"type": "function_call_output", "call_id": "call_round_trip_weather", "output": "Paris is sunny."},
        ]
        original: Final = deepcopy(history)

        messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=history, responses_api_request={}
        )

        assert [item.get("role") for item in messages] == ["user", "assistant", "tool"]
        assistant: Final = messages[1]
        assert [call["id"] for call in assistant["tool_calls"]] == ["call_round_trip_weather"]
        assert [call["function"]["name"] for call in assistant["tool_calls"]] == ["get_weather"]
        content: Final = assistant["content"]
        assert isinstance(content, list)
        text_parts: Final = tuple(block["text"] for block in content if block.get("type") == "text")
        assert text_parts[0] == "I found a forecast source."
        replayed_searches: Final = tuple(
            ResponseFunctionWebSearch.model_validate_json(text[text.index("{") :])
            for text in text_parts
            if "web_search_call" in text
        )
        assert replayed_searches == (search,)
        assert messages[2]["tool_call_id"] == "call_round_trip_weather"
        assert messages[2]["content"] == "Paris is sunny."
        assert history == original

    @pytest.mark.parametrize(
        "leading_text", ((), ({"type": "text", "text": "Let me look that up."},)), ids=("alone", "after_text")
    )
    @pytest.mark.parametrize(
        ("server_tool_use", "expected_input"),
        (
            (
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_01Pending",
                    "name": "web_fetch",
                    "input": {"url": _FETCHED_URL},
                },
                {"url": _FETCHED_URL},
            ),
            (
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_01Pending",
                    "name": "web_search",
                    "input": {"query": "python"},
                },
                {"query": "python"},
            ),
        ),
        ids=("web_fetch", "web_search"),
    )
    def test_pending_claude_web_call_replays_to_anthropic_as_its_own_server_tool_use(
        self,
        leading_text: tuple[Mapping[str, object], ...],
        server_tool_use: Mapping[str, object],
        expected_input: Mapping[str, object],
    ) -> None:
        response: Final = _anthropic_turn_on_responses((*leading_text, server_tool_use, _WEATHER_TOOL_USE))
        history: Final = [
            {"role": "user", "content": "Use the web and check the weather in Paris."},
            *(item.model_dump(exclude_none=True) for item in response.output),
            {"type": "function_call_output", "call_id": "toolu_01Weather", "output": "Paris is sunny."},
        ]

        anthropic_turns: Final = anthropic_messages_pt(
            messages=LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=history, responses_api_request={}
            ),
            model="claude-sonnet-5-5",
            llm_provider="anthropic",
        )

        assert [turn["role"] for turn in anthropic_turns] == ["user", "assistant", "user"]
        assert [block for block in anthropic_turns[1]["content"] if block["type"] != "text"] == [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01Pending",
                "name": server_tool_use["name"],
                "input": expected_input,
            },
            {"type": "tool_use", "id": "toolu_01Weather", "name": "get_weather", "input": {"city": "Paris"}},
        ]
        assert [(block["type"], block["tool_use_id"]) for block in anthropic_turns[2]["content"]] == [
            ("tool_result", "toolu_01Weather")
        ]

    @pytest.mark.parametrize(
        ("call_id", "status"),
        (("ws_srvtoolu_01Fetch", "completed"), ("ws_68a1b2c3d4", "in_progress"), ("srvtoolu_01Fetch", "in_progress")),
        ids=("completed-claude-call", "pending-non-claude-call", "pending-unprefixed-id"),
    )
    def test_web_call_that_is_not_a_pending_claude_call_replays_as_text_only(
        self, call_id: str, status: Literal["completed", "in_progress"]
    ) -> None:
        search: Final = ResponseFunctionWebSearch(
            id=call_id, type="web_search_call", status=status, action=ActionOpenPage(type="open_page", url=_FETCHED_URL)
        )

        messages: Final = (
            LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
                input_item=search.model_dump(exclude_none=True)
            )
        )

        assert messages == [
            {"role": "assistant", "content": "Hosted web search: " + search.model_dump_json(exclude_none=True)}
        ]

    @pytest.mark.parametrize(
        "action",
        (
            ActionSearch(
                type="search",
                query="hosted search history",
                queries=["hosted search history", "search replay"],
                sources=[ActionSearchSource(type="url", url="https://example.com/search-result")],
            ),
            ActionOpenPage(type="open_page", url="https://example.com/opened-page"),
            ActionFind(type="find_in_page", url="https://example.com/find-page", pattern="search history"),
        ),
        ids=("search", "open_page", "find"),
    )
    @pytest.mark.parametrize("status", ("completed", "failed"))
    def test_replays_typed_search_action_without_client_tool_call(
        self,
        action: ActionSearch | ActionOpenPage | ActionFind,
        status: Literal["completed", "failed"],
    ) -> None:
        search: Final = ResponseFunctionWebSearch(
            id="ws_replayed_search", type="web_search_call", status=status, action=action
        )
        input_item: Final = search.model_dump(exclude_none=True)
        original: Final = deepcopy(input_item)

        messages: Final = (
            LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
                input_item=input_item
            )
        )

        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert not messages[0].get("tool_calls")
        content: Final = messages[0].get("content")
        assert isinstance(content, str)
        replayed: Final = ResponseFunctionWebSearch.model_validate_json(content[content.index("{") :])
        assert replayed == search
        assert input_item == original

    def test_replays_search_without_action(self) -> None:
        input_item: Final = {"type": "web_search_call", "id": "ws_no_action", "status": "completed"}

        messages: Final = (
            LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
                input_item=input_item
            )
        )

        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        content: Final = messages[0].get("content")
        assert isinstance(content, str)
        assert json.loads(content[content.index("{") :]) == input_item

    @pytest.mark.parametrize(
        "fields",
        (
            {"status": "completed"},
            {"id": "ws_invalid"},
            {"id": 42, "status": "completed"},
            {"id": "ws_invalid", "status": "invalid"},
            {"id": "ws_invalid", "status": "completed", "action": None},
            {"id": "ws_invalid", "status": "completed", "action": 42},
            {"id": "ws_invalid", "status": "completed", "action": {"type": "invalid"}},
            {"id": "ws_invalid", "status": "completed", "action": {"type": "find_in_page"}},
        ),
        ids=(
            "missing-id",
            "missing-status",
            "invalid-id",
            "invalid-status",
            "null-action",
            "invalid-action-type",
            "unknown-action",
            "incomplete-action",
        ),
    )
    def test_rejects_search_with_other_invalid_fields(self, fields: Mapping[str, object]) -> None:
        with pytest.raises(litellm.BadRequestError, match="Invalid web_search_call input item") as error:
            LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=[{"type": "web_search_call", **fields}], responses_api_request={}
            )

        assert error.value.status_code == 400

    def test_names_the_missing_search_id_in_the_error(self) -> None:
        with pytest.raises(litellm.BadRequestError, match=r"input\[1\]\.id: Field required") as error:
            LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=[
                    {"role": "user", "content": "Open example.com"},
                    {
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {"type": "open_page", "url": "https://example.com/"},
                    }
                ],
                responses_api_request={},
            )

        assert error.value.param == "input[1].id"

    @pytest.mark.parametrize("order", ((0, 1, 2, 3), (1, 0, 3, 2), (1, 3, 0, 2)))
    @pytest.mark.parametrize("modify_params", (False, True))
    @pytest.mark.parametrize("structured_content", (False, True))
    def test_search_replay_preserves_client_tool_result_adjacency(
        self,
        monkeypatch: pytest.MonkeyPatch,
        order: tuple[int, int, int, int],
        modify_params: bool,
        structured_content: bool,
    ) -> None:
        monkeypatch.setattr(litellm, "modify_params", modify_params)
        searches: Final = tuple(
            ResponseFunctionWebSearch(
                id=f"ws_search_{index}",
                type="web_search_call",
                status="completed",
                action=ActionSearch(
                    type="search",
                    query=f"search query {index}",
                    queries=[f"search query {index}"],
                    sources=[ActionSearchSource(type="url", url=f"https://example.com/result-{index}")],
                ),
            )
            for index in (1, 2)
        )
        replay_items: Final = (
            {
                "type": "function_call",
                "name": "get_weather",
                "call_id": "call_weather",
                "arguments": '{"city":"Paris"}',
            },
            searches[0].model_dump(exclude_none=True),
            {"type": "function_call", "name": "get_time", "call_id": "call_time", "arguments": "{}"},
            searches[1].model_dump(exclude_none=True),
        )
        history: Final = [
            {"role": "user", "content": "Research the forecast and call get_weather."},
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "I will check the forecast."}]
                if structured_content
                else "I will check the forecast.",
            },
            *(replay_items[index] for index in order),
            {"role": "assistant", "content": [{"type": "output_text", "text": "I found two sources."}]},
            {"type": "function_call_output", "call_id": "call_weather", "output": "Paris is sunny."},
            {"type": "function_call_output", "call_id": "call_time", "output": "12:00"},
        ]
        original: Final = deepcopy(history)

        messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=history, responses_api_request={}
        )

        assert [message.get("role") for message in messages] == ["user", "assistant", "tool", "tool"]
        assistant: Final = messages[1]
        assert [call["id"] for call in assistant["tool_calls"]] == ["call_weather", "call_time"]
        assert [call["function"]["name"] for call in assistant["tool_calls"]] == ["get_weather", "get_time"]
        assert messages[2]["tool_call_id"] == "call_weather"
        assert messages[2]["content"] == "Paris is sunny."
        assert messages[3]["tool_call_id"] == "call_time"
        assert messages[3]["content"] == "12:00"
        content: Final = assistant["content"]
        assert isinstance(content, list)
        text_parts: Final = tuple(block["text"] for block in content if block.get("type") == "text")
        assert text_parts[0] == "I will check the forecast."
        assert text_parts[-1] == "I found two sources."
        replayed_searches: Final = tuple(
            ResponseFunctionWebSearch.model_validate_json(text[text.index("{") :])
            for text in text_parts
            if "web_search_call" in text
        )
        assert replayed_searches == searches
        assert history == original

        provider_messages: Final = anthropic_messages_pt(
            messages=messages, model="claude-fable-5-1", llm_provider="anthropic"
        )

        assert [message["role"] for message in provider_messages] == ["user", "assistant", "user"]
        assistant_blocks: Final = provider_messages[1]["content"]
        result_blocks: Final = provider_messages[2]["content"]
        assert [block["id"] for block in assistant_blocks if block.get("type") == "tool_use"] == [
            "call_weather",
            "call_time",
        ]
        assert [block["tool_use_id"] for block in result_blocks if block.get("type") == "tool_result"] == [
            "call_weather",
            "call_time",
        ]
        assert [block["content"] for block in result_blocks if block.get("type") == "tool_result"] == [
            "Paris is sunny.",
            "12:00",
        ]
        assert [block["text"] for block in assistant_blocks if block.get("type") == "text"] == list(text_parts)
        assert history == original


BRIDGED_CHAT_COMPLETION_ID = "chatcmpl-dfa2da3a-1586-4ff7-b64e-f59c692a5d11"


def _bridged_chat_completion_response(**overrides):
    defaults = dict(
        id=BRIDGED_CHAT_COMPLETION_ID,
        created=1717000000,
        model="claude-sonnet-4-5",
        object="chat.completion",
        choices=[
            Choices(
                index=0,
                finish_reason="stop",
                message=Message(role="assistant", content="apple"),
            )
        ],
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    defaults.update(overrides)
    return ModelResponse(**defaults)


def _bridged_output_items(response, item_type):
    return [item for item in response.output if getattr(item, "type", None) == item_type]


class TestBridgedOutputItemIdPrefixes:
    """Bridged output items must carry Responses API ID prefixes (issue #27333).

    Native OpenAI Responses rejects a replayed history whose message item ID does not
    begin with "msg", so leaking the upstream chatcmpl-* ID makes the conversation
    impossible to hand off from a bridged provider to OpenAI.
    """

    def _transform(self, chat_completion_response):
        return LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            request_input="Say the single word: apple",
            responses_api_request={},
            chat_completion_response=chat_completion_response,
        )

    @pytest.mark.parametrize(
        "tool_type,result_kind,expected_sources",
        [
            (
                "web_search",
                "valid",
                {"srvtoolu_01Search": ["https://example.com/one"], "srvtoolu_02Search": ["https://example.com/two"]},
            ),
            (
                "web_search_preview",
                "valid",
                {"srvtoolu_01Search": ["https://example.com/one"], "srvtoolu_02Search": ["https://example.com/two"]},
            ),
            ("function", "valid", {}),
            ("web_search", "unpaired", {"srvtoolu_01Search": ["https://example.com/one"]}),
            ("web_search", "web_fetch", {"srvtoolu_02Search": ["https://example.com/two"]}),
            ("web_search", "error", {"srvtoolu_01Search": [], "srvtoolu_02Search": ["https://example.com/two"]}),
        ],
    )
    def test_anthropic_web_search_output_mapping(self, tool_type, result_kind, expected_sources):
        call_ids: Final = ("srvtoolu_01Search", "srvtoolu_02Search")
        valid_results: Final = (
            {
                "type": "web_search_tool_result",
                "tool_use_id": call_ids[0],
                "content": [{"type": "web_search_result", "url": "https://example.com/one"}],
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": call_ids[1],
                "content": [{"type": "web_search_result", "url": "https://example.com/two"}],
            },
        )
        first_result: Final = (
            {**valid_results[0], "type": "web_fetch_tool_result"}
            if result_kind == "web_fetch"
            else {**valid_results[0], "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"}}
            if result_kind == "error"
            else valid_results[0]
        )
        results: Final = (first_result,) if result_kind == "unpaired" else (first_result, valid_results[1])
        message: Final = Message(
            role="assistant",
            content="answer",
            tool_calls=[
                ChatCompletionMessageToolCall(
                    id=call_id,
                    type="function",
                    function=Function(name="web_search", arguments=json.dumps({"query": query})),
                )
                for call_id, query in zip(call_ids, ("one", "two"), strict=True)
            ]
            + [
                ChatCompletionMessageToolCall(
                    id="toolu_regular",
                    type="function",
                    function=Function(name="get_weather", arguments='{"city":"Paris"}'),
                )
            ],
            provider_specific_fields={
                "web_search_results": results,
                "web_search_calls": [
                    build_web_search_call(
                        tool_id=result["tool_use_id"],
                        tool_input={"query": "one" if result["tool_use_id"].endswith("01Search") else "two"},
                        result=result,
                    )
                    for result in results
                    if tool_type != "function" and result["type"] == "web_search_tool_result"
                ],
            },
        )
        request_tools: Final = (
            [{"type": "function", "name": "web_search", "parameters": {"type": "object"}}]
            if tool_type == "function"
            else [{"type": tool_type}]
        )
        response: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            request_input="search",
            responses_api_request={"tools": request_tools},
            chat_completion_response=_bridged_chat_completion_response(
                choices=[Choices(index=0, finish_reason="stop", message=message)]
            ),
        )
        search_items: Final = {
            item.id.removeprefix("ws_"): item for item in response.output if item.type == "web_search_call"
        }
        function_ids: Final = {item.call_id for item in response.output if item.type == "function_call"}

        assert set(search_items) == set(expected_sources)
        assert function_ids == set(call_ids).difference(expected_sources) | {"toolu_regular"}
        assert [item.content[0].text for item in response.output if item.type == "message"] == ["answer"]
        for call_id, item in search_items.items():
            assert item.status == ("failed" if result_kind == "error" and call_id.endswith("01Search") else "completed")
            assert item.action.type == "search"
            assert item.action.query == ("one" if call_id.endswith("01Search") else "two")
            assert item.action.queries == [item.action.query]
            assert [source.url for source in item.action.sources] == expected_sources[call_id]

    def test_message_item_id_uses_msg_prefix(self):
        response = self._transform(_bridged_chat_completion_response())

        message_items = _bridged_output_items(response, "message")
        assert len(message_items) == 1
        assert message_items[0].id.startswith("msg_")

    def test_message_item_id_does_not_leak_chat_completion_id(self):
        response = self._transform(_bridged_chat_completion_response())

        for item in _bridged_output_items(response, "message"):
            assert item.id != BRIDGED_CHAT_COMPLETION_ID
            assert not item.id.startswith("chatcmpl-")

    def test_message_item_ids_are_unique_across_responses(self):
        first = self._transform(_bridged_chat_completion_response())
        second = self._transform(_bridged_chat_completion_response())

        first_id = _bridged_output_items(first, "message")[0].id
        second_id = _bridged_output_items(second, "message")[0].id
        assert first_id != second_id

    def _reasoning_items(self):
        message = Message(role="assistant", content="apple")
        message.reasoning_content = "thinking about fruit"
        choice = Choices(index=0, finish_reason="stop", message=message)
        return LiteLLMCompletionResponsesConfig._extract_reasoning_output_items(
            chat_completion_response=_bridged_chat_completion_response(),
            choices=[choice],
        )

    def test_reasoning_item_id_uses_rs_prefix(self):
        items = self._reasoning_items()

        assert len(items) == 1
        assert items[0].id.startswith("rs_")

    def test_reasoning_item_id_is_not_a_salted_hash(self):
        """Python's hash() is salted per process, so the old rs_{hash(...)} ID for the
        same reasoning text differed between workers and across restarts."""
        suffix = self._reasoning_items()[0].id.removeprefix("rs_")

        assert not suffix.lstrip("-").isdigit()
        assert not suffix.startswith("-")


class TestStreamingSnapshotItemIds:
    """The response.completed snapshot must reuse the streamed item ID (issue #27333).

    The incremental events already minted msg_* IDs while the final snapshot went back
    through the non-streaming transform, so a streaming client replaying the snapshot
    sent back an ID it had never been shown.
    """

    def _make_iterator(self):
        from unittest.mock import Mock

        import litellm
        from litellm.responses.litellm_completion_transformation.streaming_iterator import (
            LiteLLMCompletionStreamingIterator,
        )

        mock_stream_wrapper = Mock(spec=litellm.CustomStreamWrapper)
        mock_stream_wrapper.logging_obj = Mock()
        return LiteLLMCompletionStreamingIterator(
            model="anthropic/claude-sonnet-4-5",
            litellm_custom_stream_wrapper=mock_stream_wrapper,
            request_input="Say the single word: apple",
            responses_api_request={},
            custom_llm_provider="anthropic",
        )

    def _make_chunk(self, content):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        return ModelResponseStream(
            id=BRIDGED_CHAT_COMPLETION_ID,
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=content, role="assistant"),
                    finish_reason=None,
                )
            ],
            created=1717000000,
            model="claude-sonnet-4-5",
            object="chat.completion.chunk",
        )

    def test_incremental_item_id_uses_msg_prefix(self):
        iterator = self._make_iterator()

        event = iterator._transform_chat_completion_chunk_to_response_api_chunk(self._make_chunk("apple"))

        assert event is not None
        assert event.item_id.startswith("msg_")
        assert event.item_id != BRIDGED_CHAT_COMPLETION_ID

    def test_completed_snapshot_reuses_streamed_item_id(self):
        iterator = self._make_iterator()

        streamed_event = iterator._transform_chat_completion_chunk_to_response_api_chunk(self._make_chunk("apple"))
        assert streamed_event is not None

        completed_event = iterator._emit_terminal_response_event(_bridged_chat_completion_response())

        assert completed_event is not None
        message_items = _bridged_output_items(completed_event.response, "message")
        assert len(message_items) == 1
        assert message_items[0].id == streamed_event.item_id

    def test_completed_snapshot_item_id_is_replayable(self):
        iterator = self._make_iterator()
        iterator._transform_chat_completion_chunk_to_response_api_chunk(self._make_chunk("apple"))

        completed_event = iterator._emit_terminal_response_event(_bridged_chat_completion_response())

        assert completed_event is not None
        for item in _bridged_output_items(completed_event.response, "message"):
            assert item.id.startswith("msg_")
            assert not item.id.startswith("chatcmpl-")

    def _make_reasoning_chunk(self, reasoning_content):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        return ModelResponseStream(
            id=BRIDGED_CHAT_COMPLETION_ID,
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(role="assistant", reasoning_content=reasoning_content),
                    finish_reason=None,
                )
            ],
            created=1717000000,
            model="claude-sonnet-4-5",
            object="chat.completion.chunk",
        )

    def _reasoning_chat_completion_response(self):
        message = Message(role="assistant", content="apple")
        message.reasoning_content = "thinking about fruit"
        return _bridged_chat_completion_response(choices=[Choices(index=0, finish_reason="stop", message=message)])

    def test_reasoning_delta_events_share_one_item_id(self):
        """The old rs_{hash(text)} ID changed with every delta, so a client accumulating
        reasoning by item ID saw a new item per chunk."""
        iterator = self._make_iterator()

        first = iterator._transform_chat_completion_chunk_to_response_api_chunk(self._make_reasoning_chunk("thinking "))
        second = iterator._transform_chat_completion_chunk_to_response_api_chunk(
            self._make_reasoning_chunk("about fruit")
        )

        assert first is not None and second is not None
        assert first.item_id.startswith("rs_")
        assert first.item_id == second.item_id

    def test_completed_snapshot_reuses_streamed_reasoning_item_id(self):
        iterator = self._make_iterator()

        streamed_event = iterator._transform_chat_completion_chunk_to_response_api_chunk(
            self._make_reasoning_chunk("thinking about fruit")
        )
        assert streamed_event is not None

        completed_event = iterator._emit_terminal_response_event(self._reasoning_chat_completion_response())

        assert completed_event is not None
        reasoning_items = _bridged_output_items(completed_event.response, "reasoning")
        assert len(reasoning_items) == 1
        assert reasoning_items[0].id == streamed_event.item_id


def test_transform_chat_completion_response_incomplete_details():
    from litellm.types.llms.openai import IncompleteDetails

    resp_length = ModelResponse(
        id="resp-length",
        choices=[Choices(index=0, finish_reason="length", message=Message(content="cutoff", role="assistant"))],
        model="gpt-4o",
    )
    result_length = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={},
        chat_completion_response=resp_length,
    )
    assert result_length.status == "incomplete"
    assert result_length.incomplete_details is not None
    assert result_length.incomplete_details.reason == "max_output_tokens"

    resp_filter = ModelResponse(
        id="resp-filter",
        choices=[Choices(index=0, finish_reason="content_filter", message=Message(content=None, role="assistant"))],
        model="gpt-4o",
    )
    result_filter = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={},
        chat_completion_response=resp_filter,
    )
    assert result_filter.status == "incomplete"
    assert result_filter.incomplete_details is not None
    assert result_filter.incomplete_details.reason == "content_filter"

    resp_refusal = ModelResponse(
        id="resp-refusal",
        choices=[Choices(index=0, finish_reason="refusal", message=Message(content=None, role="assistant"))],
        model="gpt-4o",
    )
    result_refusal = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={},
        chat_completion_response=resp_refusal,
    )
    assert result_refusal.status == "incomplete"
    assert result_refusal.incomplete_details is not None
    assert result_refusal.incomplete_details.reason == "content_filter"

    existing_details = IncompleteDetails(reason="content_filter")
    resp_existing = ModelResponse(
        id="resp-existing",
        choices=[Choices(index=0, finish_reason="length", message=Message(content="cutoff", role="assistant"))],
        model="gpt-4o",
    )
    resp_existing.incomplete_details = existing_details
    result_existing = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={},
        chat_completion_response=resp_existing,
    )
    assert result_existing.status == "incomplete"
    assert result_existing.incomplete_details == existing_details


def test_transform_chat_completion_response_null_finish_reason_is_incomplete():
    """
    A choice with no finish signal (e.g. Gemini thinking consuming the whole
    output budget, or a provider that never sent one) must not report
    status "completed". Output at the requested cap reads as
    max_output_tokens; below it, no reason can be claimed.
    """
    choice_at_cap = Choices.model_construct(
        index=0,
        finish_reason=None,
        message=Message(content="", role="assistant"),
    )
    resp_at_cap = ModelResponse(
        id="resp-null-cap",
        choices=[choice_at_cap],
        model="gemini-2.5-pro",
        usage=Usage(prompt_tokens=10, completion_tokens=60, total_tokens=70),
    )
    result_at_cap = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={"max_output_tokens": 60},
        chat_completion_response=resp_at_cap,
    )
    assert result_at_cap.status == "incomplete"
    assert result_at_cap.incomplete_details is not None
    assert result_at_cap.incomplete_details.reason == "max_output_tokens"

    choice_under_cap = Choices.model_construct(
        index=0,
        finish_reason=None,
        message=Message(content="", role="assistant"),
    )
    resp_under_cap = ModelResponse(
        id="resp-null-under",
        choices=[choice_under_cap],
        model="gemini-2.5-pro",
        usage=Usage(prompt_tokens=10, completion_tokens=30, total_tokens=40),
    )
    result_under_cap = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={"max_output_tokens": 60},
        chat_completion_response=resp_under_cap,
    )
    assert result_under_cap.status == "incomplete"
    assert result_under_cap.incomplete_details is None

    resp_empty = ModelResponse(id="resp-empty", choices=[], model="gemini-2.5-pro")
    result_empty = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={},
        chat_completion_response=resp_empty,
    )
    assert result_empty.status == "incomplete"


def test_transform_chat_completion_response_echoes_request_params():
    """
    A chat completion response never carries the caller's request fields, so
    the bridged response echoes them from the request. Before this fix
    temperature reported 0 and the rest reported None or empty defaults.
    """
    resp = ModelResponse(
        id="resp-echo",
        choices=[Choices(index=0, finish_reason="stop", message=Message(content="hi", role="assistant"))],
        model="gpt-4o",
    )
    result = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={
            "temperature": 0.7,
            "top_p": 0.9,
            "max_output_tokens": 128,
            "instructions": "be terse",
            "metadata": {"trace": "abc"},
            "user": "user-123",
            "truncation": "disabled",
            "store": True,
            "parallel_tool_calls": True,
        },
        chat_completion_response=resp,
    )
    assert result.temperature == 0.7
    assert result.top_p == 0.9
    assert result.max_output_tokens == 128
    assert result.instructions == "be terse"
    assert result.metadata == {"trace": "abc"}
    assert result.user == "user-123"
    assert result.truncation == "disabled"
    assert result.store is True
    assert result.parallel_tool_calls is True

    # Fields the request never set fall back to the response defaults.
    result_unset = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={},
        chat_completion_response=resp,
    )
    assert result_unset.temperature is None
    assert result_unset.metadata == {}
    assert result_unset.parallel_tool_calls is False
    assert result_unset.tools == []
    assert result_unset.text == {}


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ({"effort": "high"}, {"effort": "high", "summary": None}),
        ({"summary": "auto"}, {"effort": None, "summary": "auto"}),
        ({"effort": "low", "summary": "detailed"}, {"effort": "low", "summary": "detailed"}),
        ({}, {"effort": None, "summary": None}),
    ],
)
def test_transform_echoes_reasoning_with_both_effort_and_summary_keys(
    requested: dict[str, object], expected: dict[str, object]
) -> None:
    response: Final = ModelResponse(
        id="resp-reasoning-echo",
        choices=[Choices(index=0, finish_reason="stop", message=Message(content="hi", role="assistant"))],
        model="gpt-4o",
    )

    result: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request={"reasoning": requested},
        chat_completion_response=response,
    )

    assert result.model_dump(mode="json")["reasoning"] == expected


@pytest.mark.parametrize(
    ("field", "invalid_value", "expected"),
    [
        ("user", 123, None),
        ("instructions", 5, None),
        ("text", "plain", {}),
        ("truncation", "bogus", None),
        ("parallel_tool_calls", "maybe", False),
    ],
)
def test_transform_drops_request_params_the_response_cannot_echo(
    field: str, invalid_value: object, expected: object
) -> None:
    request: Final[dict[str, object]] = {"temperature": 0.7, field: invalid_value}
    response: Final = ModelResponse(
        id="resp-invalid-echo",
        choices=[Choices(index=0, finish_reason="stop", message=Message(content="hi", role="assistant"))],
        model="gpt-4o",
    )

    result: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="test prompt",
        responses_api_request=request,
        chat_completion_response=response,
    )

    assert getattr(result, field) == expected, f"invalid {field} value {invalid_value!r}"
    assert result.temperature == 0.7, f"valid temperature was dropped with invalid {field}"


@pytest.mark.parametrize("stream", [True, False])
async def test_bridge_rejects_untranslatable_tool_choice_with_a_400(stream: bool):
    with pytest.raises(litellm.BadRequestError) as exc_info:
        await litellm.aresponses(
            model="anthropic/claude-haiku-4-5",
            input="Which fruit is red?",
            tools=[{"type": "function", "name": "lookup_fruit", "parameters": {"type": "object"}}],
            tool_choice={"type": "web_search_tool"},
            stream=stream,
            api_key="sk-unused",
        )
    assert exc_info.value.status_code == 400
    assert "tool_choice={'type': 'web_search_tool'}" in str(exc_info.value)


def test_cache_control_on_user_message():
    """cache_control on a user message should be passed through to GenericChatCompletionMessage"""
    input_item = {
        "role": "user",
        "content": "Hello, world!",
        "cache_control": {"type": "ephemeral"},
    }

    result = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=input_item
    )

    assert len(result) == 1
    msg = result[0]
    assert msg["role"] == "user"
    assert msg.get("cache_control") == {"type": "ephemeral"}


def test_cache_control_on_assistant_message():
    """cache_control on an assistant message should be passed through"""
    input_item = {
        "role": "assistant",
        "content": "I can help with that.",
        "cache_control": {"type": "ephemeral"},
    }

    result = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=input_item
    )

    assert len(result) == 1
    msg = result[0]
    assert msg["role"] == "assistant"
    assert msg.get("cache_control") == {"type": "ephemeral"}


def test_no_cache_control_when_absent():
    """Messages without cache_control should not have the field set"""
    input_item = {
        "role": "user",
        "content": "Hello",
    }

    result = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=input_item
    )

    assert len(result) == 1
    msg = result[0]
    assert "cache_control" not in msg


_NULL_USER_ITEM: Final = {"role": "user", "content": None}
_QUESTION_ITEM: Final = {"role": "user", "content": "What is 2+2?"}
_ANSWER_ITEM: Final = {"role": "assistant", "content": "Four."}


@pytest.mark.parametrize("item_cache_control", (False, True))
@pytest.mark.parametrize(
    "input_item",
    (_QUESTION_ITEM, _ANSWER_ITEM, _NULL_USER_ITEM, {"role": "user"}),
    ids=("user", "assistant", "null_content", "no_content_key"),
)
def test_single_object_input_is_read_like_a_one_item_list(
    input_item: dict[str, object], item_cache_control: bool
) -> None:
    marked_item: Final = {**input_item, "cache_control": {"type": "ephemeral"}}
    listed: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=cast(ResponseInputParam, [marked_item]),
        responses_api_request={},
        item_cache_control=item_cache_control,
        route_fills_empty_user_turns=lambda: True,
    )
    single: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=cast(ResponseInputParam, marked_item),
        responses_api_request={},
        item_cache_control=item_cache_control,
        route_fills_empty_user_turns=lambda: True,
    )
    assert single == listed


def _bridged_turns(
    model: str, provider: str | None, items: Sequence[Mapping[str, object]]
) -> list[tuple[object, object]]:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=cast(ResponseInputParam, list(items)),
        responses_api_request={},
        custom_llm_provider=provider,
    )
    return [(message["role"], message.get("content")) for message in result["messages"]]


@pytest.mark.parametrize(
    ("model", "provider"),
    (
        ("bedrock/us.anthropic.claude-opus-5-5", "bedrock"),
        ("bedrock/invoke/us.anthropic.claude-opus-5-5", "bedrock"),
        ("anthropic/claude-opus-5-5", "anthropic"),
        ("vertex_ai/claude-opus-5-5", "vertex_ai"),
        ("azure_ai/claude-opus-5-5", "azure_ai"),
    ),
)
@pytest.mark.parametrize(
    "empty_user_item", (_NULL_USER_ITEM, {"role": "user"}), ids=("null_content", "no_content_key")
)
def test_a_final_user_input_item_without_content_stays_an_empty_user_turn(
    model: str, provider: str, empty_user_item: dict[str, object]
) -> None:
    assert _bridged_turns(
        model,
        provider,
        (
            _QUESTION_ITEM,
            {"role": "assistant", "content": None},
            {"type": "item_reference", "id": "msg_earlier"},
            _ANSWER_ITEM,
            empty_user_item,
        ),
    ) == [("user", "What is 2+2?"), ("assistant", "Four."), ("user", "")]


_ARN_DEPLOYMENT: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc"
_ROUTED_BASE_MODEL_CASES: Final = (
    pytest.param({"model_info": {"base_model": "anthropic.claude-opus-5-5"}}, [("user", "")], id="model_info_base_model"),
    pytest.param({"model_info": {}}, [], id="no_base_model"),
    pytest.param(
        {"base_model": "", "model_info": {"base_model": "anthropic.claude-opus-5-5"}},
        [("user", "")],
        id="empty_request_base_model_falls_back",
    ),
    pytest.param(
        {"base_model": "amazon.nova-pro-v1:0", "model_info": {"base_model": "anthropic.claude-opus-5-5"}},
        [],
        id="request_base_model_wins",
    ),
)


@pytest.mark.parametrize(("request_kwargs", "expected_tail"), _ROUTED_BASE_MODEL_CASES)
def test_an_arn_deployment_reads_its_model_from_model_info_base_model_like_chat_inference(
    request_kwargs: dict[str, object], expected_tail: list[tuple[object, object]]
) -> None:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=_ARN_DEPLOYMENT,
        input=cast(ResponseInputParam, [_QUESTION_ITEM, _ANSWER_ITEM, _NULL_USER_ITEM]),
        responses_api_request={},
        custom_llm_provider="bedrock",
        **request_kwargs,
    )

    assert [(message["role"], message.get("content")) for message in result["messages"]] == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
        *expected_tail,
    ]


@pytest.mark.parametrize(("request_kwargs", "expected_tail"), _ROUTED_BASE_MODEL_CASES)
def test_an_arn_deployment_follow_up_reads_its_model_from_model_info_base_model_like_chat_inference(
    request_kwargs: dict[str, object], expected_tail: list[tuple[object, object]]
) -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "Four."}],
            litellm_session_id=None,
        )

    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=_ARN_DEPLOYMENT,
        input=cast(ResponseInputParam, [_NULL_USER_ITEM]),
        responses_api_request={"previous_response_id": "resp_stored"},
        custom_llm_provider="bedrock",
        **request_kwargs,
    )

    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_kwargs=request_kwargs,
            request_input=cast(ResponseInputParam, [_NULL_USER_ITEM]),
        )
    )

    assert [(message["role"], message.get("content")) for message in request["messages"]] == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
        *expected_tail,
    ]


@pytest.mark.parametrize(
    ("items", "expected"),
    (
        ((_NULL_USER_ITEM,), []),
        ((_QUESTION_ITEM, _NULL_USER_ITEM), [("user", "What is 2+2?")]),
        ((_QUESTION_ITEM, _ANSWER_ITEM), [("user", "What is 2+2?"), ("assistant", "Four.")]),
        (
            (_QUESTION_ITEM, _ANSWER_ITEM, _NULL_USER_ITEM, {"role": "user", "content": "And 3+3?"}),
            [("user", "What is 2+2?"), ("assistant", "Four."), ("user", "And 3+3?")],
        ),
    ),
    ids=("lone", "after_a_user_item", "ending_on_an_assistant_item", "before_a_later_item"),
)
def test_a_user_input_item_without_content_is_dropped_where_no_assistant_turn_would_end_the_request(
    items: Sequence[Mapping[str, object]], expected: list[tuple[object, object]]
) -> None:
    assert _bridged_turns("bedrock/us.anthropic.claude-opus-5-5", "bedrock", items) == expected


@pytest.mark.parametrize(
    ("model", "provider"),
    (
        ("moonshot/kimi-k3", "moonshot"),
        ("bedrock/us.amazon.nova-2-lite-v1:0", "bedrock"),
        ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", "bedrock"),
        ("anthropic/claude-sonnet-4-5-20250929", "anthropic"),
    ),
    ids=("sends_empty_text_as_is", "nova", "claude_with_prefill_on_converse", "claude_with_prefill_on_anthropic"),
)
def test_a_final_user_input_item_without_content_stays_dropped_on_routes_that_need_no_empty_turn(
    model: str, provider: str
) -> None:
    assert _bridged_turns(model, provider, (_QUESTION_ITEM, _ANSWER_ITEM, _NULL_USER_ITEM)) == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
    ]


def test_a_final_user_input_item_without_content_stays_dropped_when_no_provider_resolves_the_model() -> None:
    assert _bridged_turns("my-batch-alias", None, (_QUESTION_ITEM, _ANSWER_ITEM, _NULL_USER_ITEM)) == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
    ]


_HIDDEN_BEDROCK_ARN: Final = "bedrock/arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123"


def _bridged_hidden_arn_turns(**request_kwargs: object) -> list[tuple[object, object]]:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=_HIDDEN_BEDROCK_ARN,
        input=cast(ResponseInputParam, [_QUESTION_ITEM, _ANSWER_ITEM, _NULL_USER_ITEM]),
        responses_api_request={},
        custom_llm_provider="bedrock",
        **request_kwargs,
    )
    return [(message["role"], message.get("content")) for message in result["messages"]]


def test_a_final_user_input_item_without_content_reads_a_hidden_arn_model_from_base_model() -> None:
    assert _bridged_hidden_arn_turns(base_model="anthropic.claude-opus-5-5")[-1] == ("user", "")
    assert _bridged_hidden_arn_turns()[-1] == ("assistant", "Four.")


def test_a_final_user_input_item_without_content_keeps_its_cache_mark_on_the_empty_user_turn() -> None:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="bedrock/us.anthropic.claude-opus-5-5",
        input=cast(
            ResponseInputParam,
            [_QUESTION_ITEM, _ANSWER_ITEM, {**_NULL_USER_ITEM, "cache_control": {"type": "ephemeral"}}],
        ),
        responses_api_request={},
        custom_llm_provider="bedrock",
    )

    assert result["messages"][-1] == {"role": "user", "content": "", "cache_control": {"type": "ephemeral"}}


@pytest.mark.parametrize("instructions", (None, "Be brief."), ids=("no_instructions", "instructions"))
@pytest.mark.parametrize("object_input", (False, True), ids=("list", "object"))
@pytest.mark.parametrize(
    "empty_user_item", (_NULL_USER_ITEM, {"role": "user"}), ids=("null_content", "no_content_key")
)
def test_a_lone_user_item_without_content_on_a_follow_up_ends_the_stored_history_on_an_empty_user_turn(
    instructions: str | None, empty_user_item: dict[str, object], object_input: bool
) -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "Four."}],
            litellm_session_id=None,
        )

    input_items: Final = cast(ResponseInputParam, empty_user_item if object_input else [empty_user_item])
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="bedrock/us.anthropic.claude-opus-5-5",
        input=input_items,
        responses_api_request={
            "previous_response_id": "resp_stored",
            **({"instructions": instructions} if instructions else {}),
        },
        custom_llm_provider="bedrock",
    )

    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=instructions,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    assert [(message["role"], message.get("content")) for message in request["messages"] if message["role"] != "system"] == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
        ("user", ""),
    ]


@pytest.mark.parametrize("object_input", (False, True), ids=("list", "object"))
def test_a_lone_user_item_without_content_on_a_follow_up_with_no_stored_turns_is_still_refused(object_input: bool) -> None:
    async def no_stored_turns(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(messages=[], litellm_session_id=None)

    input_items: Final = cast(ResponseInputParam, _NULL_USER_ITEM if object_input else [_NULL_USER_ITEM])
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="bedrock/us.anthropic.claude-opus-5-5",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_unknown"},
        custom_llm_provider="bedrock",
    )

    with pytest.raises(litellm.BadRequestError, match="Previous response with id 'resp_unknown' not found"):
        asyncio.run(
            LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
                previous_response_id="resp_unknown",
                litellm_completion_request=chat_request,
                instructions=None,
                session_lookup=no_stored_turns,
                request_input=input_items,
            )
        )


def test_a_user_input_item_without_content_between_function_calls_keeps_them_in_one_turn() -> None:
    def call(call_id: str) -> dict[str, object]:
        return {"type": "function_call", "call_id": call_id, "name": "f", "arguments": "{}"}

    def output(call_id: str) -> dict[str, object]:
        return {"type": "function_call_output", "call_id": call_id, "output": "ok"}

    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="bedrock/us.anthropic.claude-opus-5-5",
        input=cast(
            ResponseInputParam, [_QUESTION_ITEM, call("c1"), _NULL_USER_ITEM, call("c2"), output("c1"), output("c2")]
        ),
        responses_api_request={},
        custom_llm_provider="bedrock",
    )

    assert [message["role"] for message in result["messages"]] == ["user", "assistant", "tool", "tool"]
    assert [call["id"] for call in result["messages"][1]["tool_calls"]] == ["c1", "c2"]


def test_callers_that_only_read_the_input_see_no_turn_for_a_user_item_without_content() -> None:
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=cast(ResponseInputParam, [_QUESTION_ITEM, _ANSWER_ITEM, _NULL_USER_ITEM]),
        responses_api_request={},
    )

    assert [(message["role"], message.get("content")) for message in messages] == [
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
    ]


def test_cache_control_on_function_call_output():
    """cache_control on a function_call_output should be passed through to tool message"""
    TOOL_CALLS_CACHE.set_cache(
        key="call_123",
        value={
            "id": "call_123",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
        },
    )

    input_item = {
        "type": "function_call_output",
        "call_id": "call_123",
        "output": '{"temp": 72}',
        "cache_control": {"type": "ephemeral"},
    }

    result = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=input_item
    )

    # Should have assistant message + tool message
    assert len(result) == 2
    tool_msg = result[1]
    assert tool_msg["role"] == "tool"
    assert tool_msg.get("cache_control") == {"type": "ephemeral"}


def test_cache_control_on_function_call():
    """cache_control on a function_call input should land on the tool call it builds"""
    input_item = {
        "type": "function_call",
        "call_id": "call_456",
        "name": "get_weather",
        "arguments": '{"city": "NYC"}',
        "cache_control": {"type": "ephemeral"},
    }

    result = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=input_item
    )

    assert len(result) == 1
    msg = result[0]
    assert msg["role"] == "assistant"
    assert "cache_control" not in msg
    assert msg["tool_calls"][0]["cache_control"] == {"type": "ephemeral"}


def test_cache_control_preserved_in_full_input_transform():
    """cache_control should survive the full transform_responses_api_input_to_messages path"""
    input_items = [
        {
            "role": "user",
            "content": "What is the weather?",
        },
        {
            "role": "assistant",
            "content": "Let me check.",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "role": "user",
            "content": "Thanks!",
            "cache_control": {"type": "ephemeral"},
        },
    ]

    result = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=input_items,
        responses_api_request={},
        item_cache_control=True,
    )

    # 3 messages, no system
    assert len(result) == 3
    assert "cache_control" not in result[0]
    assert result[1].get("cache_control") == {"type": "ephemeral"}
    assert result[2].get("cache_control") == {"type": "ephemeral"}


def test_cache_control_propagated_to_last_content_block_for_list_content():
    """
    For Anthropic/Bedrock, an item-level cache_control over list content activates
    prompt caching only as a mark on the last content block, so the bridge moves
    it there instead of keeping a message-level copy the hook's census would also count.
    """
    input_item = {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "first block"},
            {"type": "input_text", "text": "last block"},
        ],
        "cache_control": {"type": "ephemeral"},
    }

    result = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=input_item
    )

    assert len(result) == 1
    msg = result[0]
    assert "cache_control" not in msg
    assert isinstance(msg["content"], list)
    assert "cache_control" not in msg["content"][0]
    assert msg["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert AnthropicCacheControlHook.count_request_cache_breakpoints(result) == 1


def test_cache_control_does_not_overwrite_existing_block_level_cache_control():
    """
    If the last content block already carries its own cache_control
    (preserved by _transform_responses_api_content_to_chat_completion_content),
    the message-level cache_control must not silently overwrite it.
    """
    input_item = {
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": "last block",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            },
        ],
        "cache_control": {"type": "ephemeral"},
    }

    result = LiteLLMCompletionResponsesConfig._transform_responses_api_input_item_to_chat_completion_message(
        input_item=input_item
    )

    assert len(result) == 1
    msg = result[0]
    assert "cache_control" not in msg
    assert msg["content"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert AnthropicCacheControlHook.count_request_cache_breakpoints(result) == 1


def test_function_call_cache_control_reaches_the_provider_tool_use_block():
    cache_control: Final = {"type": "ephemeral"}
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[
            {"role": "user", "content": "Summarize the gateway latency report."},
            {
                "type": "function_call",
                "call_id": "call_cached_tool_use",
                "name": "get_latency_report",
                "arguments": '{"service": "gateway"}',
                "cache_control": cache_control,
            },
            {"type": "function_call_output", "call_id": "call_cached_tool_use", "output": "p50 120ms"},
        ],
        responses_api_request={},
        item_cache_control=True,
    )

    anthropic_turns: Final = anthropic_messages_pt(
        messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic"
    )
    tool_use_block: Final = anthropic_turns[1]["content"][0]
    assert tool_use_block["type"] == "tool_use"
    assert tool_use_block["cache_control"] == cache_control

    bedrock_blocks: Final = _bedrock_converse_messages_pt(
        messages=messages, model="us.anthropic.claude-sonnet-4-6", llm_provider="bedrock"
    )[1]["content"]
    tool_use_index: Final = next(index for index, block in enumerate(bedrock_blocks) if "toolUse" in block)
    assert "cachePoint" in bedrock_blocks[tool_use_index + 1]


def test_assistant_text_merged_into_a_function_call_turn_keeps_its_cache_control():
    cache_control: Final = {"type": "ephemeral"}
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[
            {"role": "user", "content": "Summarize the gateway latency report."},
            {
                "type": "function_call",
                "call_id": "call_merged_text",
                "name": "get_latency_report",
                "arguments": '{"service": "gateway"}',
            },
            {"role": "assistant", "content": "Looking that up now.", "cache_control": cache_control},
            {"type": "function_call_output", "call_id": "call_merged_text", "output": "p50 120ms"},
        ],
        responses_api_request={},
        item_cache_control=True,
    )

    assert len(messages) == 3
    assert messages[1]["cache_control"] == cache_control

    anthropic_turns: Final = anthropic_messages_pt(
        messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic"
    )
    text_block: Final = anthropic_turns[1]["content"][0]
    assert text_block["type"] == "text"
    assert text_block["cache_control"] == cache_control

    bedrock_blocks: Final = _bedrock_converse_messages_pt(
        messages=messages, model="us.anthropic.claude-sonnet-4-6", llm_provider="bedrock"
    )[1]["content"]
    assert any("cachePoint" in block for block in bedrock_blocks)


def test_assistant_text_merged_behind_earlier_text_puts_cache_control_on_the_last_block():
    cache_control: Final = {"type": "ephemeral"}
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[
            {"role": "user", "content": "Summarize the gateway latency report."},
            {
                "type": "function_call",
                "call_id": "call_two_texts",
                "name": "get_latency_report",
                "arguments": '{"service": "gateway"}',
            },
            {"role": "assistant", "content": "Looking that up now."},
            {"role": "assistant", "content": "One moment.", "cache_control": cache_control},
            {"type": "function_call_output", "call_id": "call_two_texts", "output": "p50 120ms"},
        ],
        responses_api_request={},
        item_cache_control=True,
    )

    merged_turn: Final = messages[1]
    assert "cache_control" not in merged_turn
    assert "cache_control" not in merged_turn["content"][0]
    assert merged_turn["content"][-1]["cache_control"] == cache_control
    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 1


def test_marked_assistant_text_merged_ahead_of_later_text_keeps_its_cache_control_on_its_block():
    cache_control: Final = {"type": "ephemeral"}
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[
            {"role": "user", "content": "Summarize the gateway latency report."},
            {
                "type": "function_call",
                "call_id": "call_marked_first_text",
                "name": "get_latency_report",
                "arguments": '{"service": "gateway"}',
            },
            {"role": "assistant", "content": "Looking that up now.", "cache_control": cache_control},
            {"role": "assistant", "content": "One moment."},
            {"type": "function_call_output", "call_id": "call_marked_first_text", "output": "p50 120ms"},
        ],
        responses_api_request={},
        item_cache_control=True,
    )

    merged_turn: Final = messages[1]
    assert "cache_control" not in merged_turn
    assert merged_turn["content"][0]["cache_control"] == cache_control
    assert "cache_control" not in merged_turn["content"][-1]
    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 1

    anthropic_turns: Final = anthropic_messages_pt(
        messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic"
    )
    blocks: Final = TypeAdapter(list[dict[str, object]]).validate_python(anthropic_turns[1]["content"])
    marked_blocks: Final = [block for block in blocks if block.get("cache_control")]
    assert len(marked_blocks) == 1
    assert marked_blocks[0]["text"] == "Looking that up now."


_CLAUDE_ON_BEDROCK: Final = "us.anthropic.claude-sonnet-4-6"
_EPHEMERAL: Final = {"type": "ephemeral"}


def _replayed_messages_from(
    turns: Sequence[Mapping[str, object]],
    current: Mapping[str, object] | None,
    *,
    model: str = _CLAUDE_ON_BEDROCK,
    tools: Sequence[Mapping[str, object]] = (),
    request_input: ResponseInputParam | None = None,
    **request_kwargs: object,
) -> Sequence[Mapping[str, object]]:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        assert previous_response_id == "resp_marked_history"
        return ChatCompletionSession(messages=list(turns), litellm_session_id=None)

    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_marked_history",
            litellm_completion_request={
                "model": model,
                "custom_llm_provider": "bedrock",
                "messages": [current] if current else [],
                **({"tools": list(tools)} if tools else {}),
            },
            instructions=None,
            session_lookup=session_lookup,
            request_kwargs=request_kwargs,
            request_input=request_input,
        )
    )
    return TypeAdapter(list[dict[str, object]]).validate_python(request["messages"])


def test_a_replayed_turn_over_the_remaining_budget_yields_its_marks_while_older_turns_keep_theirs():
    three_marked_blocks: Final = [
        {"type": "text", "text": f"block {index}", "cache_control": _EPHEMERAL} for index in range(3)
    ]
    replayed_turns: Final = [
        {"role": "user", "content": "turn 0", "cache_control": _EPHEMERAL},
        {"role": "user", "content": "turn 1", "cache_control": _EPHEMERAL},
        {"role": "user", "content": three_marked_blocks},
        {"role": "user", "content": "turn 3", "cache_control": _EPHEMERAL},
    ]

    messages: Final = _replayed_messages_from(
        replayed_turns, {"role": "user", "content": "newest", "cache_control": _EPHEMERAL}
    )

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == MAX_CACHE_CONTROL_BLOCKS
    assert [AnthropicCacheControlHook._count_cache_control_blocks(message) for message in messages] == [1, 1, 0, 1, 1]
    assert messages[2] == {
        "role": "user",
        "content": [{"type": "text", "text": f"block {index}"} for index in range(3)],
    }


def test_replayed_session_turns_yield_their_cache_control_to_the_newest_markers():
    replayed_turns: Final = [
        {"role": "user", "content": f"turn {index}", "cache_control": _EPHEMERAL} for index in range(5)
    ]

    messages: Final = _replayed_messages_from(
        replayed_turns, {"role": "user", "content": "newest", "cache_control": _EPHEMERAL}
    )
    assert ["cache_control" in message for message in messages] == [False, False, True, True, True, True]
    assert messages[0] == {"role": "user", "content": "turn 0"}
    assert messages[-1] == {"role": "user", "content": "newest", "cache_control": _EPHEMERAL}


def test_a_replayed_claude_search_call_is_dropped_off_anthropic_while_the_turns_keep_their_cache_marks():
    search_call: Final = {
        "id": "srvtoolu_search",
        "type": "function",
        "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
    }
    weather_call: Final = {
        "id": "toolu_weather",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
    }
    replayed_turns: Final = [
        {"role": "user", "content": "turn 0", "cache_control": _EPHEMERAL},
        {"role": "assistant", "content": None, "tool_calls": [search_call, weather_call]},
        {"role": "tool", "tool_call_id": "srvtoolu_search", "content": "get_weather"},
        {"role": "tool", "tool_call_id": "toolu_weather", "content": "18C"},
        *({"role": "user", "content": f"turn {index}", "cache_control": _EPHEMERAL} for index in range(1, 4)),
    ]

    messages: Final = _replayed_messages_from(
        replayed_turns, {"role": "user", "content": "newest", "cache_control": _EPHEMERAL}
    )

    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "user", "user", "user", "user"]
    assert messages[1]["tool_calls"] == [weather_call]
    assert messages[2]["tool_call_id"] == "toolu_weather"
    assert ["cache_control" in message for message in messages] == [False, False, False, True, True, True, True]


def test_a_marked_tool_takes_a_slot_from_the_replayed_turns():
    replayed_turns: Final = [
        {"role": "user", "content": f"turn {index}", "cache_control": _EPHEMERAL} for index in range(3)
    ]
    marked_tool: Final = {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object"}},
        "cache_control": _EPHEMERAL,
    }

    messages: Final = _replayed_messages_from(
        replayed_turns, {"role": "user", "content": "newest", "cache_control": _EPHEMERAL}, tools=[marked_tool]
    )

    assert ["cache_control" in message for message in messages] == [False, True, True, True]


@pytest.mark.parametrize(
    "request_kwargs",
    [{"cache_control": _EPHEMERAL}, {"extra_body": {"cache_control": _EPHEMERAL}}],
    ids=["top_level", "extra_body"],
)
def test_a_top_level_cache_control_takes_a_slot_from_the_replayed_turns(request_kwargs: Mapping[str, object]):
    replayed_turns: Final = [
        {"role": "user", "content": f"turn {index}", "cache_control": _EPHEMERAL} for index in range(3)
    ]

    messages: Final = _replayed_messages_from(
        replayed_turns, {"role": "user", "content": "newest", "cache_control": _EPHEMERAL}, **request_kwargs
    )

    assert ["cache_control" in message for message in messages] == [False, True, True, True]


def test_a_null_cache_control_on_the_current_turn_takes_no_slot_from_the_replayed_turns():
    current: Final = {"role": "user", "content": [{"type": "text", "text": "newest", "cache_control": None}]}

    messages: Final = _replayed_messages_from(list(_marked_turns(4)), current)

    assert ["cache_control" in message for message in messages[:4]] == [True, True, True, True]


@pytest.mark.parametrize("drop_params", [False, True])
def test_replayed_marks_a_provider_would_refuse_drop_with_or_without_drop_params(drop_params: bool):
    replayed_turns: Final = [{"role": "user", "content": "turn 0", "cache_control": {"type": "forever"}}]
    current: Final = {"role": "user", "content": "newest"}

    assert _replayed_messages_from(replayed_turns, current, drop_params=drop_params)[0] == {
        "role": "user",
        "content": "turn 0",
    }


def test_replayed_tool_marks_drop_for_nova_without_drop_params():
    replayed_turns: Final = [
        {"role": "user", "content": "Summarize the gateway latency report."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_latency_report", "arguments": "{}"},
                    "cache_control": _EPHEMERAL,
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "p50 12 ms", "cache_control": _EPHEMERAL},
    ]

    messages: Final = _replayed_messages_from(
        replayed_turns, {"role": "user", "content": "newest"}, model="us.amazon.nova-2-lite-v1:0"
    )

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 0
    assert messages[2] == {"role": "tool", "tool_call_id": "call_1", "content": "p50 12 ms"}


def test_replayed_marks_stay_untouched_for_a_target_without_cache_points():
    replayed_turns: Final = [
        {"role": "user", "content": f"turn {index}", "cache_control": _EPHEMERAL} for index in range(5)
    ]

    messages: Final = _replayed_messages_from(
        replayed_turns, {"role": "user", "content": "newest"}, model="meta.llama3-70b-instruct-v1:0"
    )

    assert messages[:5] == replayed_turns


def test_the_marked_empty_user_turn_a_follow_up_restores_takes_a_slot_from_the_replayed_marks():
    stored_turns: Final[tuple[Mapping[str, object], ...]] = (
        *_marked_turns(MAX_CACHE_CONTROL_BLOCKS - 1),
        {"role": "user", "content": "last stored turn", "cache_control": _EPHEMERAL},
        {"role": "assistant", "content": "Four."},
    )
    marked_empty_item: Final[dict[str, object]] = {**_NULL_USER_ITEM, "cache_control": _EPHEMERAL}

    messages: Final = _replayed_messages_from(
        stored_turns,
        None,
        model="us.anthropic.claude-opus-5-5",
        request_input=cast(ResponseInputParam, [marked_empty_item]),
    )

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == MAX_CACHE_CONTROL_BLOCKS
    assert messages[-1] == {"role": "user", "content": "", "cache_control": _EPHEMERAL}


_MARKED_LOOKUP_TOOL: Final = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object"}},
    "cache_control": _EPHEMERAL,
}


def _follow_up_ending_on_a_marked_empty_item(
    current_items: Sequence[Mapping[str, object]], marked_tools: int
) -> Sequence[Mapping[str, object]]:
    return _replayed_messages_from(
        ({"role": "user", "content": "Remember the number 7."}, {"role": "assistant", "content": "OK."}),
        current_items[0] if current_items else None,
        model="us.anthropic.claude-opus-5-5",
        tools=(_MARKED_LOOKUP_TOOL,) * marked_tools,
        request_input=cast(
            ResponseInputParam, [*current_items, {**_NULL_USER_ITEM, "cache_control": _EPHEMERAL}]
        ),
        drop_params=True,
        cache_control=_EPHEMERAL,
    )


def test_the_marked_empty_user_turn_a_follow_up_restores_yields_its_mark_to_a_full_request_under_drop_params():
    messages: Final = _follow_up_ending_on_a_marked_empty_item((), MAX_CACHE_CONTROL_BLOCKS - 1)

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 0
    assert messages[-1] == {"role": "user", "content": ""}


def test_the_marked_empty_user_turn_a_follow_up_restores_keeps_the_newest_request_mark_under_drop_params():
    messages: Final = _follow_up_ending_on_a_marked_empty_item(
        ({"role": "assistant", "content": "Seven.", "cache_control": _EPHEMERAL},), MAX_CACHE_CONTROL_BLOCKS - 2
    )

    assert messages[-2:] == [
        {"role": "assistant", "content": "Seven."},
        {"role": "user", "content": "", "cache_control": _EPHEMERAL},
    ]


def _bridged_request(
    *items: Mapping[str, object],
    model: str = f"bedrock/{_CLAUDE_ON_BEDROCK}",
    custom_llm_provider: str = "bedrock",
    tools: Sequence[Mapping[str, object]] = (),
    **kwargs: object,
) -> Sequence[Mapping[str, object]]:
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=cast(ResponseInputParam, list(items)),  # cast-ok: cache_control is not a key of the input TypedDicts
        responses_api_request=cast(  # cast-ok: cache_control is not a key of the tool TypedDicts
            ResponsesAPIOptionalRequestParams, {"instructions": "Be brief.", "tools": list(tools)}
        ),
        custom_llm_provider=custom_llm_provider,
        **kwargs,
    )
    return TypeAdapter(list[dict[str, object]]).validate_python(request["messages"])


def _marked_turns(count: int) -> tuple[Mapping[str, object], ...]:
    return tuple({"role": "user", "content": f"turn {index}", "cache_control": _EPHEMERAL} for index in range(count))


def test_marks_past_the_provider_cap_reach_it_as_sent_without_drop_params():
    messages: Final = _bridged_request(*_marked_turns(5))

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == MAX_CACHE_CONTROL_BLOCKS + 1


@pytest.mark.parametrize("drop_params", [{"drop_params": True}, {"drop_params": "true"}], ids=["bool", "string"])
def test_marks_past_the_provider_cap_keep_the_newest_under_drop_params(drop_params: Mapping[str, object]):
    messages: Final = _bridged_request(*_marked_turns(5), **drop_params)

    assert ["cache_control" in message for message in messages] == [False, False, True, True, True, True]
    assert messages[1] == {"role": "user", "content": "turn 0"}


def test_marks_past_the_provider_cap_inside_one_message_keep_the_newest_under_drop_params():
    parts: Final = tuple(
        {"type": "input_text", "text": f"part {index}", "cache_control": _EPHEMERAL} for index in range(1, 6)
    )

    messages: Final = _bridged_request({"role": "user", "content": list(parts)}, drop_params=True)

    content: Final = TypeAdapter(list[dict[str, object]]).validate_python(messages[-1]["content"])
    assert ["cache_control" in part for part in content] == [False, True, True, True, True]


def test_global_drop_params_keeps_the_newest_marks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "drop_params", True)

    messages: Final = _bridged_request(*_marked_turns(5))

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == MAX_CACHE_CONTROL_BLOCKS


def test_a_marked_tool_takes_a_slot_from_the_request_marks_under_drop_params():
    marked_tool: Final = {
        "type": "function",
        "name": "lookup",
        "parameters": {"type": "object"},
        "cache_control": _EPHEMERAL,
    }

    messages: Final = _bridged_request(*_marked_turns(4), tools=[marked_tool], drop_params=True)

    assert ["cache_control" in message for message in messages] == [False, False, True, True, True]


@pytest.mark.parametrize(
    "request_kwargs",
    [{"cache_control": _EPHEMERAL}, {"extra_body": {"cache_control": _EPHEMERAL}}],
    ids=["top_level", "extra_body"],
)
def test_a_top_level_cache_control_takes_a_slot_from_the_request_marks_under_drop_params(
    request_kwargs: Mapping[str, object],
):
    messages: Final = _bridged_request(*_marked_turns(4), drop_params=True, **request_kwargs)

    assert ["cache_control" in message for message in messages] == [False, False, True, True, True]


def test_an_item_mark_replaces_a_null_mark_on_its_last_block():
    item: Final = {
        "role": "user",
        "content": [{"type": "input_text", "text": "x", "cache_control": None}],
        "cache_control": _EPHEMERAL,
    }

    assert _bridged_request(item)[1]["content"] == [{"type": "text", "text": "x", "cache_control": _EPHEMERAL}]


_MARKED_TOOL_ROUND_TRIP: Final = (
    {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}", "cache_control": _EPHEMERAL},
    {"type": "function_call_output", "call_id": "call_1", "output": "42", "cache_control": _EPHEMERAL},
    {"role": "user", "content": "thanks", "cache_control": _EPHEMERAL},
)


def _marked_tool_round_trip_marks(messages: Sequence[Mapping[str, object]]) -> tuple[bool, bool, bool]:
    tool_calls: Final = TypeAdapter(list[dict[str, object]]).validate_python(messages[1]["tool_calls"])
    return ("cache_control" in tool_calls[0], "cache_control" in messages[2], "cache_control" in messages[3])


def test_nova_gets_no_marks_on_tool_calls_and_results_under_drop_params():
    nova: Final = "bedrock/us.amazon.nova-2-lite-v1:0"

    assert _marked_tool_round_trip_marks(_bridged_request(*_MARKED_TOOL_ROUND_TRIP, model=nova)) == (True, True, True)
    assert _marked_tool_round_trip_marks(_bridged_request(*_MARKED_TOOL_ROUND_TRIP, model=nova, drop_params=True)) == (
        False,
        False,
        True,
    )


def test_claude_keeps_marks_on_tool_calls_and_results_under_drop_params():
    assert _marked_tool_round_trip_marks(_bridged_request(*_MARKED_TOOL_ROUND_TRIP, drop_params=True)) == (
        True,
        True,
        True,
    )


@pytest.mark.parametrize("value", [1, "ephemeral", ["ephemeral"], {"type": "forever"}])
def test_a_cache_control_value_the_provider_would_refuse_reaches_it_as_sent_without_drop_params(value: object):
    assert _bridged_request({"role": "user", "content": "hi", "cache_control": value})[1] == {
        "role": "user",
        "content": "hi",
        "cache_control": value,
    }


@pytest.mark.parametrize("value", [1, "ephemeral", ["ephemeral"], {"type": "forever"}])
def test_a_cache_control_value_the_provider_would_refuse_is_dropped_under_drop_params(value: object):
    assert _bridged_request({"role": "user", "content": "hi", "cache_control": value}, drop_params=True)[1] == {
        "role": "user",
        "content": "hi",
    }


def test_drop_params_keeps_a_valid_mark_with_its_ttl_and_without_unknown_keys():
    marked: Final = {"role": "user", "content": "hi", "cache_control": {"type": "ephemeral", "ttl": "1h", "extra": 1}}

    assert _bridged_request(marked, drop_params=True)[1] == {
        "role": "user",
        "content": "hi",
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }


def test_a_marked_developer_item_reaches_a_claude_target_as_a_marked_system_message():
    developer: Final = {
        "role": "developer",
        "content": "Answer in French.",
        "name": "policy",
        "cache_control": _EPHEMERAL,
    }

    assert _bridged_request(developer)[1] == {
        "role": "system",
        "content": "Answer in French.",
        "cache_control": _EPHEMERAL,
    }


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("gemini/gemini-2.5-flash", "gemini"),
        ("mistral/mistral-small-latest", "mistral"),
        ("bedrock/meta.llama3-70b-instruct-v1:0", "bedrock"),
        ("openrouter/openai/gpt-5", "openrouter"),
        ("databricks/databricks-meta-llama-3-3-70b-instruct", "databricks"),
        ("snowflake/llama-claude-distill", "snowflake"),
    ],
)
def test_item_marks_stay_off_a_target_without_cache_points(model: str, custom_llm_provider: str):
    messages: Final = _bridged_request(
        {"role": "system", "content": "House rules", "cache_control": _EPHEMERAL},
        {"role": "developer", "content": "Answer in French.", "cache_control": _EPHEMERAL},
        {"role": "user", "content": "hi"},
        model=model,
        custom_llm_provider=custom_llm_provider,
    )

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 0
    assert messages[2] == {"role": "developer", "content": "Answer in French."}


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("databricks/databricks-claude-sonnet-4", "databricks"),
        ("dashscope/qwen-plus", "dashscope"),
        ("minimax/MiniMax-M2", "minimax"),
        ("zai/glm-4.6", "zai"),
        ("sap/anthropic--claude-4-sonnet", "sap"),
        ("openrouter/anthropic/claude-sonnet-4.5", "openrouter"),
        ("openrouter/google/gemini-2.5-flash", "openrouter"),
        ("snowflake/claude-sonnet-4-5", "snowflake"),
        ("anthropic/my-gateway-model", "anthropic"),
    ],
)
def test_item_marks_reach_a_target_whose_chat_route_keeps_them(model: str, custom_llm_provider: str):
    messages: Final = _bridged_request(
        {"role": "system", "content": "House rules", "cache_control": _EPHEMERAL},
        model=model,
        custom_llm_provider=custom_llm_provider,
    )

    assert messages[1] == {"role": "system", "content": "House rules", "cache_control": _EPHEMERAL}


def test_a_block_mark_reaches_a_target_without_cache_points_as_before():
    block: Final = {"type": "input_text", "text": "House rules", "cache_control": _EPHEMERAL}

    messages: Final = _bridged_request(
        {"role": "system", "content": [block]}, model="gemini/gemini-2.5-flash", custom_llm_provider="gemini"
    )

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 1


_APPLICATION_INFERENCE_PROFILE: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"


def test_an_application_inference_profile_keeps_its_item_marks_without_drop_params():
    messages: Final = _bridged_request(
        {"role": "system", "content": "House rules", "cache_control": _EPHEMERAL},
        model=f"bedrock/{_APPLICATION_INFERENCE_PROFILE}",
    )

    assert messages[1] == {"role": "system", "content": "House rules", "cache_control": _EPHEMERAL}


def test_an_application_inference_profile_gets_no_item_marks_under_drop_params():
    messages: Final = _bridged_request(
        {"role": "system", "content": "House rules", "cache_control": _EPHEMERAL},
        {"role": "user", "content": "Summarize the gateway latency report."},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_latency_report",
            "arguments": "{}",
            "cache_control": _EPHEMERAL,
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "p50 12 ms", "cache_control": _EPHEMERAL},
        model=f"bedrock/{_APPLICATION_INFERENCE_PROFILE}",
        drop_params=True,
    )

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 0


def test_a_bedrock_deployment_keeps_item_marks_by_its_own_flag_not_a_siblings_on_the_same_model(
    local_model_cost_map: None,
):
    from litellm import Router

    Router(
        model_list=[
            {
                "model_name": "opted-in",
                "litellm_params": {"model": "bedrock/moonshotai.kimi-k3", "aws_region_name": "us-east-1"},
                "model_info": {"id": "opted-in-id", "supports_bedrock_converse_cache_point": True},
            }
        ]
    )
    marked_system: Final = {"role": "system", "content": "House rules", "cache_control": _EPHEMERAL}

    def bridged_system(model_info: Mapping[str, object]) -> Mapping[str, object]:
        return _bridged_request(marked_system, model="bedrock/moonshotai.kimi-k3", model_info=model_info)[1]

    assert (
        bridged_system({"id": "flagless-id"}),
        bridged_system({"id": "opted-in-id", "supports_bedrock_converse_cache_point": True}),
        bridged_system({"id": "openai-flagged-id", "supports_prompt_cache_breakpoint": True}),
    ) == ({"role": "system", "content": "House rules"}, marked_system, {"role": "system", "content": "House rules"})


def test_the_shared_input_transform_keeps_every_item_mark_for_a_request_it_sends():
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=cast(ResponseInputParam, list(_marked_turns(5))),  # cast-ok: cache_control is not an input TypedDict key
        responses_api_request={},
        item_cache_control=True,
    )

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == MAX_CACHE_CONTROL_BLOCKS + 1


def test_guardrails_and_token_counting_read_the_input_as_if_it_carried_no_item_marks():
    marked_turns: Final = list(_marked_turns(5))

    inspected: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=cast(ResponseInputParam, marked_turns),  # cast-ok: cache_control is not an input TypedDict key
        responses_api_request={},
    )
    unmarked: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=cast(ResponseInputParam, [{"role": "user", "content": turn["content"]} for turn in marked_turns]),
        responses_api_request={},
    )

    assert inspected == unmarked


def test_a_single_item_input_reads_the_same_whether_or_not_item_marks_are_kept():
    single_item: Final = cast(  # cast-ok: a bare item where the input list belongs, as some clients send it
        ResponseInputParam, {"type": "message", "role": "user", "content": "hi"}
    )

    inspected: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=single_item, responses_api_request={}
    )
    sent: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=single_item, responses_api_request={}, item_cache_control=True
    )

    assert inspected == sent


@pytest.mark.parametrize("index", [0, 1, 2])
def test_convert_response_function_tool_call_keeps_the_index_it_is_given(index: int) -> None:
    item: Final = ResponseFunctionToolCall(
        id="fc_x",
        type="function_call",
        status="completed",
        arguments='{"city":"Paris"}',
        call_id="call_x",
        name="get_weather",
    )

    tool_call: Final = (
        LiteLLMCompletionResponsesConfig.convert_response_function_tool_call_to_chat_completion_tool_call(
            tool_call_item=item, index=index
        )
    )

    assert tool_call["index"] == index


def test_transform_request_reads_service_tier_from_responses_api_request() -> None:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="databricks/dbrx",
        input="hello",
        responses_api_request={"service_tier": "priority"},
        custom_llm_provider="databricks",
    )

    assert result["service_tier"] == "priority"


_COMPACTION_BLOCK: Final = {"type": "compaction", "content": "Earlier turns covered the Tokyo trip."}


_COMPACTION_REQUESTED: Final = ResponsesAPIOptionalRequestParams(
    context_management=[{"type": "compaction", "compact_threshold": 50000}]
)
_SUMMARY_AS_TEXT: Final = {"role": "user", "content": _COMPACTION_BLOCK["content"]}


def _anthropic_form_context_management(edit: Mapping[str, object]) -> ResponsesAPIOptionalRequestParams:
    return cast(  # cast-ok: Anthropic's native {"edits": [...]} form, which the param type does not declare
        ResponsesAPIOptionalRequestParams, {"context_management": {"edits": [edit]}}
    )


@pytest.mark.parametrize(
    ("model", "responses_api_request", "replayed_compaction"),
    [
        (
            "anthropic/claude-sonnet-5-5",
            _COMPACTION_REQUESTED,
            {
                "role": "assistant",
                "content": None,
                "provider_specific_fields": {"compaction_blocks": [_COMPACTION_BLOCK]},
            },
        ),
        (
            "anthropic/claude-sonnet-5-5",
            _anthropic_form_context_management({"type": "compact_20260112"}),
            {
                "role": "assistant",
                "content": None,
                "provider_specific_fields": {"compaction_blocks": [_COMPACTION_BLOCK]},
            },
        ),
        ("anthropic/claude-sonnet-5-5", ResponsesAPIOptionalRequestParams(), _SUMMARY_AS_TEXT),
        (
            "anthropic/claude-sonnet-5-5",
            _anthropic_form_context_management({"type": "clear_tool_uses_20250919"}),
            _SUMMARY_AS_TEXT,
        ),
        ("gemini/gemini-3.8-flash", _COMPACTION_REQUESTED, _SUMMARY_AS_TEXT),
        ("bedrock/claude_platform/claude-sonnet-5-5", _COMPACTION_REQUESTED, _SUMMARY_AS_TEXT),
    ],
)
def test_compaction_input_item_replays_as_a_compaction_block_only_when_anthropic_compacts(
    model: str, responses_api_request: ResponsesAPIOptionalRequestParams, replayed_compaction: Mapping[str, object]
) -> None:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=cast(
            ResponseInputParam,
            [
                {"type": "compaction", "id": "cmp_openai", "encrypted_content": "gAAAAABopaque"},
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                {"role": "user", "content": "And Osaka?"},
            ],
        ),
        responses_api_request=responses_api_request,
    )

    assert [dict(message) for message in result["messages"]] == [
        replayed_compaction,
        {"role": "user", "content": "And Osaka?"},
    ]


def _replayed_compacted_answer(model: str, context_management: object) -> list[tuple[object, object, object]]:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[
                Message(
                    role="assistant",
                    content="Day one, Asakusa.",
                    provider_specific_fields={"compaction_blocks": [_COMPACTION_BLOCK]},
                ),
                {"role": "user", "content": "Day two?"},
                Message(role="assistant", content="Ueno."),
            ],
            litellm_session_id=None,
        )

    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_compacted",
            litellm_completion_request={
                "model": model,
                "messages": [{"role": "user", "content": "And Osaka?"}],
                **({"context_management": context_management} if context_management else {}),
            },
            instructions=None,
            session_lookup=session_lookup,
        )
    )
    return [
        (
            message.get("role"),
            message.get("content"),
            (message.get("provider_specific_fields") or {}).get("compaction_blocks"),
        )
        for message in request["messages"]
    ]


_TURNS_AFTER_THE_COMPACTED_ANSWER: Final = [
    ("user", "Day two?", None),
    ("assistant", "Ueno.", None),
    ("user", "And Osaka?", None),
]
_ANSWER_AFTER_SUMMARY: Final = [
    ("user", _COMPACTION_BLOCK["content"], None),
    ("assistant", "Day one, Asakusa.", None),
    *_TURNS_AFTER_THE_COMPACTED_ANSWER,
]


@pytest.mark.parametrize(
    ("model", "context_management", "replayed"),
    [
        (
            "anthropic/claude-sonnet-5-5",
            _COMPACTION_REQUESTED["context_management"],
            [("assistant", "Day one, Asakusa.", [_COMPACTION_BLOCK]), *_TURNS_AFTER_THE_COMPACTED_ANSWER],
        ),
        ("anthropic/claude-sonnet-5-5", None, _ANSWER_AFTER_SUMMARY),
        (
            "bedrock/claude_platform/claude-sonnet-5-5",
            _COMPACTION_REQUESTED["context_management"],
            _ANSWER_AFTER_SUMMARY,
        ),
        ("gpt-5.6", _COMPACTION_REQUESTED["context_management"], _ANSWER_AFTER_SUMMARY),
    ],
)
def test_stored_compacted_answer_replays_its_block_only_when_anthropic_compacts(
    model: str, context_management: object, replayed: list[tuple[object, object, object]]
) -> None:
    assert _replayed_compacted_answer(model, context_management) == replayed


def test_summary_replay_drops_the_history_its_compaction_item_replaces() -> None:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gemini/gemini-3.8-flash",
        input=cast(
            ResponseInputParam,
            [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "Plan a Tokyo trip."},
                {"role": "assistant", "content": "Day one, Asakusa."},
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                {"role": "user", "content": "And Osaka?"},
            ],
        ),
        responses_api_request=_COMPACTION_REQUESTED,
    )

    assert [dict(message) for message in result["messages"]] == [
        {"role": "system", "content": "Answer briefly."},
        _SUMMARY_AS_TEXT,
        {"role": "user", "content": "And Osaka?"},
    ]


@pytest.mark.parametrize(
    ("call", "output"),
    [
        pytest.param(
            {"type": "function_call", "call_id": "call_weather", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_weather", "output": "Rain."},
            id="function_call",
        ),
        pytest.param(
            {"type": "custom_tool_call", "call_id": "call_patch", "name": "apply_patch", "input": "*** Begin Patch"},
            {"type": "custom_tool_call_output", "call_id": "call_patch", "output": "Done."},
            id="custom_tool_call",
        ),
    ],
)
def test_summary_replay_keeps_a_call_its_compaction_item_replaces_when_a_later_output_answers_it(
    call: Mapping[str, str], output: Mapping[str, str]
) -> None:
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gemini/gemini-3.8-flash",
        input=cast(
            ResponseInputParam,
            [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "Plan a Tokyo trip."},
                call,
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                output,
            ],
        ),
        responses_api_request=_COMPACTION_REQUESTED,
    )["messages"]

    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool"]
    assert dict(messages[1]) == _SUMMARY_AS_TEXT
    assert [tool_call["id"] for tool_call in messages[2]["tool_calls"]] == [output["call_id"]]
    assert messages[3]["tool_call_id"] == output["call_id"]


_ANSWERED_THINKING: Final = {"type": "thinking", "thinking": "Need Osaka weather.", "signature": "sig_osaka"}
_CHECKING_OSAKA: Final = {
    "type": "message",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Checking Osaka."}],
}


def _reasoning_item(item_id: str, thinking: Mapping[str, str]) -> Mapping[str, object]:
    return {"type": "reasoning", "id": item_id, "summary": [], "encrypted_content": encode_thinking_blocks([thinking])}


def _hosted_search(search_id: str, status: str) -> Mapping[str, object]:
    return {
        "type": "web_search_call",
        "id": search_id,
        "status": status,
        "action": {"type": "search", "query": search_id, "queries": [search_id], "sources": []},
    }


@pytest.mark.parametrize(
    ("last_search_status", "replayed_thinking"),
    [
        pytest.param("in_progress", None, id="paused_turn"),
        pytest.param("completed", [_ANSWERED_THINKING], id="finished_turn"),
    ],
)
def test_a_new_message_after_a_paused_search_turn_replays_only_that_turn_without_its_thinking(
    last_search_status: str, replayed_thinking: list[Mapping[str, str]] | None
) -> None:
    tokyo_thinking: Final = {"type": "thinking", "thinking": "Need Tokyo weather.", "signature": "sig_tokyo"}
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-sonnet-5-5",
        input=cast(
            ResponseInputParam,
            [
                {"role": "user", "content": "Plan a Tokyo trip."},
                _reasoning_item("rs_tokyo", tokyo_thinking),
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Tokyo is sunny."}],
                },
                _hosted_search("ws_srvtoolu_01Tokyo", "completed"),
                {"role": "user", "content": "Now Osaka."},
                _reasoning_item("rs_osaka", _ANSWERED_THINKING),
                _CHECKING_OSAKA,
                _hosted_search("ws_srvtoolu_02Osaka", "completed"),
                _hosted_search("ws_srvtoolu_03Osaka", last_search_status),
                {"role": "user", "content": "Please continue."},
            ],
        ),
        responses_api_request=ResponsesAPIOptionalRequestParams(),
    )["messages"]

    assert [message["role"] for message in messages] == ["user", "assistant", "user", "assistant", "user"]
    assert messages[1].get("thinking_blocks") == [tokyo_thinking]
    assert messages[3].get("thinking_blocks") == replayed_thinking


def test_summary_replay_keeps_only_the_reasoning_of_the_turn_whose_call_a_later_output_answers() -> None:
    tokyo_thinking: Final = {"type": "thinking", "thinking": "Need Tokyo weather.", "signature": "sig_tokyo"}
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-sonnet-5-5",
        input=cast(
            ResponseInputParam,
            [
                {"role": "user", "content": "Plan a Tokyo trip."},
                _reasoning_item("rs_tokyo", tokyo_thinking),
                {"type": "function_call", "call_id": "call_tokyo", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_tokyo", "output": "Sun."},
                _reasoning_item("rs_osaka", _ANSWERED_THINKING),
                _CHECKING_OSAKA,
                {"type": "function_call", "call_id": "call_osaka", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call", "call_id": "call_kyoto", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_kyoto", "output": "Clouds."},
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                {"type": "function_call_output", "call_id": "call_osaka", "output": "Rain."},
            ],
        ),
        responses_api_request=ResponsesAPIOptionalRequestParams(),
    )["messages"]

    assert [message["role"] for message in messages] == ["user", "assistant", "tool"]
    assert dict(messages[0]) == _SUMMARY_AS_TEXT
    assert messages[1]["thinking_blocks"] == [_ANSWERED_THINKING]
    assert [tool_call["id"] for tool_call in messages[1]["tool_calls"]] == ["call_osaka"]


def test_native_compaction_replay_moves_a_call_its_compaction_item_splits_from_its_output_after_the_block() -> None:
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-sonnet-5-5",
        input=cast(
            ResponseInputParam,
            [
                {"role": "user", "content": "Plan a Tokyo trip."},
                _reasoning_item("rs_osaka", _ANSWERED_THINKING),
                _CHECKING_OSAKA,
                {"type": "function_call", "call_id": "call_osaka", "name": "get_weather", "arguments": "{}"},
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                {"type": "function_call_output", "call_id": "call_osaka", "output": "Rain."},
            ],
        ),
        responses_api_request=_COMPACTION_REQUESTED,
    )["messages"]

    assert [message["role"] for message in messages] == ["user", "assistant", "assistant", "tool"]
    assert messages[0]["content"] == "Plan a Tokyo trip."
    assert messages[1]["provider_specific_fields"] == {"compaction_blocks": [_COMPACTION_BLOCK]}
    assert messages[2]["thinking_blocks"] == [_ANSWERED_THINKING]
    assert [tool_call["id"] for tool_call in messages[2]["tool_calls"]] == ["call_osaka"]
    assert messages[3]["tool_call_id"] == "call_osaka"


@pytest.mark.parametrize(
    "responses_api_request",
    [
        pytest.param(_COMPACTION_REQUESTED, id="native_compaction_block"),
        pytest.param(ResponsesAPIOptionalRequestParams(), id="summary_as_text"),
    ],
)
def test_compaction_replay_invents_no_call_for_an_output_whose_call_was_never_stored(
    responses_api_request: ResponsesAPIOptionalRequestParams,
) -> None:
    async def no_stored_turns(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(messages=[], litellm_session_id=None)

    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-sonnet-5-5",
        input=cast(
            ResponseInputParam,
            [
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                {"type": "function_call_output", "call_id": "call_never_stored", "output": "Rain."},
            ],
        ),
        responses_api_request=ResponsesAPIOptionalRequestParams(
            **responses_api_request,
            tools=[{"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "strict": False}],
        ),
    )

    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_unknown",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=no_stored_turns,
            input_replaces_history=True,
        )
    )

    assert not any(message.get("tool_calls") for message in request["messages"])


@pytest.mark.parametrize(
    ("responses_api_request", "expected_turns"),
    [
        pytest.param(
            _COMPACTION_REQUESTED,
            [
                ("user", ()),
                ("assistant", ("call_0",)),
                ("tool", "Sunny."),
                ("assistant", ()),
                ("assistant", ("call_0",)),
                ("tool", "Rain."),
            ],
            id="native_compaction_block",
        ),
        pytest.param(
            ResponsesAPIOptionalRequestParams(),
            [("user", ()), ("assistant", ("call_0",)), ("tool", "Rain.")],
            id="summary_as_text",
        ),
    ],
)
def test_compaction_replay_moves_only_the_call_a_later_output_answers_when_an_earlier_call_reused_its_id(
    responses_api_request: ResponsesAPIOptionalRequestParams, expected_turns: list[tuple[str, object]]
) -> None:
    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-sonnet-5-5",
        input=cast(
            ResponseInputParam,
            [
                {"role": "user", "content": "Plan a Tokyo trip."},
                {"type": "function_call", "call_id": "call_0", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_0", "output": "Sunny."},
                _reasoning_item("rs_osaka", _ANSWERED_THINKING),
                _CHECKING_OSAKA,
                {"type": "function_call", "call_id": "call_0", "name": "get_weather", "arguments": "{}"},
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                {"type": "function_call_output", "call_id": "call_0", "output": "Rain."},
            ],
        ),
        responses_api_request=responses_api_request,
    )["messages"]

    assert [
        (
            message["role"],
            message["content"]
            if message["role"] == "tool"
            else tuple(tool_call["id"] for tool_call in message.get("tool_calls") or ()),
        )
        for message in messages
    ] == expected_turns
    assert messages[-2]["thinking_blocks"] == [_ANSWERED_THINKING]


def _continued_chain_request(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        assert previous_response_id == "resp_turn_1"
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "turn 1"}], litellm_session_id="chain-session"
        )

    return asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_turn_1",
            litellm_completion_request={
                "model": _CLAUDE_ON_BEDROCK,
                "custom_llm_provider": "bedrock",
                "messages": [{"role": "user", "content": "turn 2"}],
                "metadata": request_kwargs.get("metadata"),
            },
            instructions=None,
            session_lookup=session_lookup,
            request_kwargs=request_kwargs,
        )
    )


@pytest.mark.parametrize(
    ("request_kwargs", "logged_metadata_key"),
    [
        (
            {
                "metadata": {"tag": "client"},
                "litellm_metadata": {CALLER_SESSION_ID_METADATA_KEY: "turn-session", "user_api_key": "hashed"},
            },
            "litellm_metadata",
        ),
        ({"metadata": {"user_api_key": "hashed"}}, "metadata"),
    ],
)
def test_a_continued_chain_logs_its_spend_under_the_chain_session_with_request_correlation(
    monkeypatch: pytest.MonkeyPatch, request_kwargs: Mapping[str, object], logged_metadata_key: str
):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    request: Final = _continued_chain_request(request_kwargs)

    assert request["litellm_trace_id"] == "chain-session"
    assert "litellm_session_id" not in request
    assert request[logged_metadata_key] == {
        **TypeAdapter(dict[str, object]).validate_python(request_kwargs[logged_metadata_key]),
        CALLER_SESSION_ID_METADATA_KEY: "chain-session",
    }
    assert request[logged_metadata_key] is request_kwargs[logged_metadata_key]


def test_a_continued_chain_leaves_the_turns_metadata_alone_without_request_correlation(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", False)
    caller_metadata: Final = {CALLER_SESSION_ID_METADATA_KEY: "turn-session", "user_api_key": "hashed"}

    request: Final = _continued_chain_request({"metadata": caller_metadata, "litellm_metadata": caller_metadata})

    assert request["litellm_trace_id"] == "chain-session"
    assert "litellm_metadata" not in request
    assert request["metadata"] == {CALLER_SESSION_ID_METADATA_KEY: "turn-session", "user_api_key": "hashed"}


@pytest.mark.parametrize("request_correlation_in_logs", [True, False])
def test_a_continued_chain_stores_the_replayed_turns_as_its_path_to_the_root(
    monkeypatch: pytest.MonkeyPatch, request_correlation_in_logs: bool
):
    """The proxy's spend log row for this turn carries the ids it replayed, so a fork off it replays only them."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", request_correlation_in_logs)

    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "turn 1"}],
            litellm_session_id="chain-session",
            previous_response_ids=("chatcmpl-root", "chatcmpl-turn-1"),
        )

    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_turn_1",
            litellm_completion_request={
                "model": _CLAUDE_ON_BEDROCK,
                "custom_llm_provider": "bedrock",
                "messages": [{"role": "user", "content": "turn 2"}],
            },
            instructions=None,
            session_lookup=session_lookup,
            request_kwargs={"litellm_metadata": {"user_api_key": "hashed"}, "metadata": {"tag": "client"}},
        )
    )

    assert request["litellm_metadata"] == {
        "user_api_key": "hashed",
        **({CALLER_SESSION_ID_METADATA_KEY: "chain-session"} if request_correlation_in_logs else {}),
        PREVIOUS_RESPONSE_IDS_METADATA_KEY: ["chatcmpl-root", "chatcmpl-turn-1"],
    }
    assert "metadata" not in request


@pytest.mark.asyncio
@pytest.mark.parametrize(("disable_counting", "buffered_usage"), ((False, None), (True, None), (True, 7)))
async def test_bridge_partial_response_on_disconnect_bills_the_relayed_chat_chunks(
    monkeypatch: pytest.MonkeyPatch, disable_counting: bool, buffered_usage: int | None
) -> None:
    from unittest.mock import MagicMock

    from litellm.responses.litellm_completion_transformation import streaming_iterator as bridge_module
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )
    from litellm.types.utils import ModelResponseStream, Usage

    monkeypatch.setattr(litellm, "disable_token_counter", disable_counting)
    monkeypatch.setattr(litellm, "cost_margin_config", {"global": {"fixed_amount": 0.001}})
    chat_stream: Final = await litellm.acompletion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "tell me a story"}],
        mock_response="The codename is AZURE-FALCON-42 and the story is long.",
        stream=True,
        api_key="test-key",
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="gpt-4o-mini",
        litellm_custom_stream_wrapper=chat_stream,
        request_input="tell me a story",
        responses_api_request={},
        custom_llm_provider="openai",
    )
    assert iterator.partial_response_on_disconnect() is None, "nothing relayed yet, nothing to bill"
    events: Final = [await iterator.__anext__() for _ in range(6)]
    relayed_text: Final = "".join(
        getattr(event, "delta", "") for event in events if event.type == "response.output_text.delta"
    )
    assert relayed_text, "the bridge should have relayed some text by now"
    if buffered_usage is not None:
        iterator.litellm_custom_stream_wrapper.chunks.append(
            ModelResponseStream(
                choices=[],
                usage=Usage(prompt_tokens=0, completion_tokens=buffered_usage, total_tokens=buffered_usage),
            )
        )

    builder_spy: Final = MagicMock(wraps=bridge_module.stream_chunk_builder)
    monkeypatch.setattr(bridge_module, "stream_chunk_builder", builder_spy)

    incomplete_event: Final = iterator.partial_response_on_disconnect()

    assert incomplete_event is not None
    assert incomplete_event.type == "response.incomplete"
    assert incomplete_event.response.status == "incomplete"
    assert builder_spy.call_count == (1 if disable_counting and buffered_usage is None else 2)
    expected: Final = (
        buffered_usage if disable_counting else litellm.token_counter(model="gpt-4o-mini", text=relayed_text)
    )
    usage: Final = incomplete_event.response.usage
    assert usage is not None
    assert (usage.output_tokens, bool(incomplete_event.response.output)) == (expected or 0, True)
    assert usage.cost is not None and usage.cost >= 0.001


async def _input_tokens_billed_on_disconnect(request_input: ResponseInputParam) -> int:
    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    chat_stream: Final = await litellm.acompletion(
        model="anthropic/claude-sonnet-5-5",
        messages=[{"role": "user", "content": "Which day is driest?"}],
        mock_response="Thursday looks driest, so plan the walking tour then.",
        stream=True,
        api_key="test-key",
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="anthropic/claude-sonnet-5-5",
        litellm_custom_stream_wrapper=chat_stream,
        request_input=request_input,
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    _ = [await iterator.__anext__() for _ in range(6)]
    incomplete_event: Final = iterator.partial_response_on_disconnect()
    assert incomplete_event is not None and incomplete_event.response.usage is not None
    return incomplete_event.response.usage.input_tokens


@pytest.mark.asyncio
async def test_bridge_partial_response_on_disconnect_bills_only_the_input_since_the_newest_compaction_item():
    since_compaction: Final = cast(
        ResponseInputParam,
        [
            {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
            {"role": "user", "content": "Which day is driest?"},
        ],
    )
    history_it_replaces: Final = cast(
        ResponseInputParam,
        [{"role": "user", "content": "Plan a Tokyo trip, day by day, with every museum and food stall. " * 200}],
    )

    assert await _input_tokens_billed_on_disconnect(
        cast(ResponseInputParam, [*history_it_replaces, *since_compaction])
    ) == await _input_tokens_billed_on_disconnect(since_compaction)


def test_a_hosted_mcp_tool_sent_to_responses_on_bedrock_converse_answers_400(monkeypatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        litellm.responses(
            model="bedrock/converse/us.openai.gpt-oss-120b-1:0",
            input="What does the deepwiki MCP server say about litellm?",
            tools=[
                {
                    "type": "mcp",
                    "server_label": "deepwiki",
                    "server_url": "https://mcp.deepwiki.com/mcp",
                    "require_approval": "never",
                }
            ],
            aws_access_key_id="AKIAHOSTEDMCP",
            aws_secret_access_key="hosted-mcp-secret",
            aws_region_name="us-east-1",
        )
    assert raised.value.status_code == 400
    assert "`deepwiki`" in str(raised.value)
    assert "litellm_proxy/mcp/" in str(raised.value)


_DEEPWIKI_MCP_TOOL: Final = MappingProxyType(
    {
        "type": "mcp",
        "server_label": "deepwiki",
        "server_url": "https://mcp.deepwiki.com/mcp",
        "require_approval": "never",
    }
)


def _function_tool(name: str) -> dict[str, object]:
    return {"type": "function", "name": name, "parameters": {"type": "object", "properties": {}}}


@pytest.mark.usefixtures(httpx_transport.__name__)
@respx.mock
@pytest.mark.parametrize("function_names", [("get_weather",), ("get_weather", "deepwiki")])
def test_a_responses_mcp_tool_choice_under_drop_params_is_dropped_and_forces_no_function(
    monkeypatch: pytest.MonkeyPatch, function_names: tuple[str, ...]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    gemini: Final = respx.post(url__regex=r"https://generativelanguage\.googleapis\.com/.*:generateContent.*").respond(
        json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "Sunny."}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "totalTokenCount": 11},
        }
    )

    litellm.responses(
        model="gemini/gemini-3.8-flash",
        input="Weather in Paris?",
        tools=[dict(_DEEPWIKI_MCP_TOOL), *map(_function_tool, function_names)],
        tool_choice={"type": "mcp", "server_label": "deepwiki"},
        drop_params=True,
        api_key="gemini-test-key",
    )

    sent: Final = json.loads(gemini.calls.last.request.content)
    assert "toolConfig" not in sent
    assert [declaration["name"] for declaration in sent["tools"][0]["function_declarations"]] == list(function_names)


@pytest.mark.usefixtures(httpx_transport.__name__)
@respx.mock
def test_a_responses_mcp_tool_choice_naming_a_server_the_request_did_not_send_stays_a_400_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    gemini: Final = respx.post(url__regex=r"https://generativelanguage\.googleapis\.com/.*:generateContent.*")

    with pytest.raises(litellm.BadRequestError, match=r"tool_choice type 'mcp'") as exc:
        litellm.responses(
            model="gemini/gemini-3.8-flash",
            input="Weather in Paris?",
            tools=[dict(_DEEPWIKI_MCP_TOOL), _function_tool("get_weather")],
            tool_choice={"type": "mcp", "server_label": "unsent"},
            drop_params=True,
            api_key="gemini-test-key",
        )

    assert "This request sends no hosted MCP tool with server_label `unsent`." in exc.value.message
    assert not gemini.called


@pytest.mark.usefixtures(httpx_transport.__name__)
@respx.mock
def test_a_responses_function_tool_choice_under_drop_params_still_forces_the_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    gemini: Final = respx.post(url__regex=r"https://generativelanguage\.googleapis\.com/.*:generateContent.*").respond(
        json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "Sunny."}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2, "totalTokenCount": 11},
        }
    )

    litellm.responses(
        model="gemini/gemini-3.8-flash",
        input="Weather in Paris?",
        tools=[dict(_DEEPWIKI_MCP_TOOL), _function_tool("get_weather")],
        tool_choice={"type": "function", "name": "get_weather"},
        drop_params=True,
        api_key="gemini-test-key",
    )

    sent: Final = json.loads(gemini.calls.last.request.content)
    assert sent["toolConfig"]["functionCallingConfig"]["allowed_function_names"] == ["get_weather"]


@pytest.mark.usefixtures(httpx_transport.__name__)
@respx.mock
def test_a_responses_mcp_tool_choice_without_drop_params_is_a_400_on_a_route_that_runs_the_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    anthropic: Final = respx.post("https://api.anthropic.com/v1/messages").respond(
        json={
            "id": "msg_weather",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "Sunny."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 9, "output_tokens": 2},
        }
    )

    with pytest.raises(litellm.BadRequestError) as raised:
        litellm.responses(
            model="anthropic/claude-haiku-5-5",
            input="What does the deepwiki MCP server say about litellm?",
            tools=[dict(_DEEPWIKI_MCP_TOOL)],
            tool_choice={"type": "mcp", "server_label": "deepwiki"},
            api_key="anthropic-test-key",
        )

    assert raised.value.status_code == 400
    assert not anthropic.called


_ANTHROPIC_MODEL: Final = "anthropic/claude-sonnet-5-5"
_WEATHER_ASK: Final = {"role": "user", "content": "Weather in Paris?"}


def _weather_call(**fields: object) -> dict[str, object]:
    return {"type": "function_call", "name": "get_weather", "arguments": "{}", **fields}


def _bridge_to(model: str, history: list[dict[str, object]], **request: object) -> dict:
    return LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=cast(ResponseInputParam, history),
        responses_api_request=cast(ResponsesAPIOptionalRequestParams, request),
        names_non_string_fields=True,
    )


@pytest.mark.parametrize("output_type", ["function_call_output", "custom_tool_call_output"])
@pytest.mark.parametrize(("call_id", "type_name"), [({"id": "call_weather"}, "dict"), (["call_weather"], "list")])
def test_a_tool_output_with_an_unhashable_call_id_is_a_400_naming_its_input_item(
    output_type: str, call_id: object, type_name: str
) -> None:
    history: Final = cast(
        ResponseInputParam,
        [
            _WEATHER_ASK,
            _weather_call(call_id="call_weather"),
            {"type": output_type, "call_id": call_id, "output": "sunny"},
        ],
    )

    with pytest.raises(litellm.BadRequestError) as raised:
        LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=history, responses_api_request={}
        )

    assert raised.value.message == (
        f"litellm.BadRequestError: Invalid type for 'input[2].call_id': expected a string, got {type_name}"
    )


def test_a_malformed_call_id_after_a_compaction_item_is_named_by_its_index_in_the_request() -> None:
    history: Final = cast(
        ResponseInputParam,
        [
            {"role": "user", "content": "Plan a Tokyo trip."},
            {"role": "assistant", "content": "Day one, Asakusa."},
            {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
            _weather_call(call_id="call_weather"),
            {"type": "function_call_output", "call_id": {"id": "call_weather"}, "output": "sunny"},
        ],
    )

    with pytest.raises(litellm.BadRequestError) as raised:
        LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=history, responses_api_request={}, only_since_compaction=True
        )

    assert "'input[4].call_id'" in raised.value.message


@pytest.mark.parametrize("call_id", [7, {"id": "call_weather"}, ["call_weather"]], ids=["int", "object", "list"])
def test_a_conversion_failure_elsewhere_is_never_blamed_on_a_call_id(call_id: object) -> None:
    history: Final = cast(
        ResponseInputParam,
        [
            _WEATHER_ASK,
            {"type": ["message"], "role": "user", "content": "Go on"},
            {"type": "function_call_output", "call_id": call_id, "output": "sunny"},
        ],
    )

    with pytest.raises((TypeError, litellm.BadRequestError)) as raised:
        LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=history, responses_api_request={}
        )

    assert "call_id" not in str(raised.value)


def test_a_tool_output_with_an_int_call_id_converts_like_its_string_form() -> None:
    def converted(call_id: object) -> list[object]:
        return list(
            LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=cast(
                    ResponseInputParam,
                    [_WEATHER_ASK, {"type": "function_call_output", "call_id": call_id, "output": "sunny"}],
                ),
                responses_api_request={},
            )
        )

    assert converted(7) == converted("7")


def test_a_non_string_role_still_converts_for_a_target_that_judges_it_itself() -> None:
    history: Final = [{"role": "user", "content": "Hi"}, {"role": ["user"], "content": "Go on"}]

    shared: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=cast(ResponseInputParam, history), responses_api_request={}
    )
    bridged: Final = _bridge_to("gemini/gemini-3.8-flash", history)

    assert [message_field(message, "role") for message in shared] == ["user", ["user"]]
    assert [message_field(message, "role") for message in bridged["messages"]] == ["user", ["user"]]


@pytest.mark.parametrize(
    ("history", "field_path", "type_name"),
    [
        pytest.param(
            [{"role": "user", "content": "Hi"}, {"role": ["user"], "content": "Go on"}],
            "input[1].role",
            "list",
            id="list_role",
        ),
        pytest.param(
            [{"role": "user", "content": "Hi"}, {"role": {"name": "user"}, "content": "Go on"}],
            "input[1].role",
            "dict",
            id="dict_role",
        ),
        pytest.param(
            [{"role": "user", "content": "Hi"}, {"role": 7, "content": "Go on"}], "input[1].role", "int", id="int_role"
        ),
        pytest.param(
            [_WEATHER_ASK, _weather_call(call_id={"id": "call_weather"})],
            "input[1].call_id",
            "dict",
            id="dict_function_call_id",
        ),
        pytest.param(
            [
                _WEATHER_ASK,
                _weather_call(call_id=7),
                {"type": "function_call_output", "call_id": "7", "output": "sunny"},
            ],
            "input[1].call_id",
            "int",
            id="int_function_call_id",
        ),
        pytest.param(
            [_WEATHER_ASK, _weather_call(id=["fc_weather"])], "input[1].id", "list", id="list_function_call_item_id"
        ),
        pytest.param(
            [
                {"role": "user", "content": "Plan a Tokyo trip."},
                {"role": "assistant", "content": "Day one, Asakusa."},
                {"type": "compaction", "id": "cmp_litellm", "encrypted_content": json.dumps(_COMPACTION_BLOCK)},
                {"role": ["user"], "content": "And Osaka?"},
            ],
            "input[3].role",
            "list",
            id="list_role_after_a_compaction_item",
        ),
    ],
)
def test_a_non_string_field_bridged_to_anthropic_is_a_400_naming_its_input_item(
    history: list[dict[str, object]], field_path: str, type_name: str
) -> None:
    with pytest.raises(litellm.BadRequestError) as raised:
        _bridge_to(_ANTHROPIC_MODEL, history, instructions="Be terse.")

    assert raised.value.message == (
        f"litellm.BadRequestError: Invalid type for '{field_path}': expected a string, got {type_name}"
    )


def test_a_non_string_role_on_an_item_that_never_reads_it_still_bridges_to_anthropic() -> None:
    history: Final = [
        _WEATHER_ASK,
        _weather_call(call_id="call_weather", role=["x"]),
        {"type": "function_call_output", "call_id": "call_weather", "output": "sunny", "role": ["x"]},
    ]

    bridged: Final = _bridge_to(_ANTHROPIC_MODEL, history)

    assert [message_field(message, "role") for message in bridged["messages"]] == ["user", "assistant", "tool"]


@pytest.mark.parametrize(
    ("history", "field_path"),
    [
        pytest.param([_WEATHER_ASK, {"role": ["user"], "content": "Go on"}], "input[2].role", id="role"),
        pytest.param(
            [
                _WEATHER_ASK,
                _weather_call(call_id="call_weather"),
                {"type": "function_call_output", "call_id": {"id": "call_weather"}, "output": "sunny"},
            ],
            "input[3].call_id",
            id="tool_output_call_id",
        ),
    ],
)
def test_a_malformed_item_after_a_codex_additional_tools_item_is_named_by_its_index_in_the_request(
    history: list[dict[str, object]], field_path: str
) -> None:
    tools_item: Final = {
        "type": "additional_tools",
        "role": "developer",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}],
    }

    with pytest.raises(litellm.BadRequestError) as raised:
        litellm.responses(
            model=_ANTHROPIC_MODEL, api_key="sk-ant-test", input=cast(ResponseInputParam, [tools_item, *history])
        )

    assert f"'{field_path}'" in raised.value.message


_HELLO: Final = {"role": "assistant", "content": "Hello!"}
_EMPTY_USER_TURN: Final = {"role": "user", "content": ""}


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "last_item", "extra_kwargs", "expected_tail"),
    [
        pytest.param("gemini/gemini-3.8-flash", None, {"role": "user"}, {}, [_HELLO, _EMPTY_USER_TURN], id="gemini"),
        pytest.param(
            "gemini-3.8-flash",
            "vertex_ai",
            {"role": "user", "content": None},
            {},
            [_HELLO, _EMPTY_USER_TURN],
            id="vertex_ai_gemini",
        ),
        pytest.param(
            "1234567890123",
            "vertex_ai",
            {"role": "user"},
            {"base_model": "vertex_ai/gemini-3.8-flash"},
            [_HELLO, _EMPTY_USER_TURN],
            id="vertex_ai_endpoint_with_a_gemini_base_model",
        ),
        pytest.param(
            "1234567890123",
            "vertex_ai",
            {"role": "user"},
            {"model_info": {"base_model": "vertex_ai/gemini-3.8-flash"}},
            [_HELLO, _EMPTY_USER_TURN],
            id="vertex_ai_endpoint_with_a_gemini_base_model_in_model_info",
        ),
        pytest.param(
            "1234567890123",
            "vertex_ai",
            {"role": "user"},
            {"base_model": "vertex_ai/claude-sonnet-4-5", "model_info": {"base_model": "vertex_ai/gemini-3.8-flash"}},
            [_HELLO],
            id="vertex_ai_endpoint_base_model_param_wins_over_model_info",
        ),
        pytest.param(
            "1234567890",
            "vertex_ai",
            {"role": "user"},
            {"api_base": "http://10.96.32.8"},
            [_HELLO, _EMPTY_USER_TURN],
            id="vertex_ai_private_service_connect_endpoint",
        ),
        pytest.param(
            "claude-sonnet-4-5", "vertex_ai", {"role": "user"}, {}, [_HELLO], id="vertex_ai_claude_accepts_it_as_before"
        ),
        pytest.param(
            "command-a-03-2025", "cohere", {"role": "user"}, {}, [_HELLO], id="cohere_accepts_a_model_turn_end"
        ),
        pytest.param(
            "gemini/gemini-3.8-flash",
            None,
            {"role": "user"},
            {"ensure_alternating_roles": True},
            [_HELLO, _EMPTY_USER_TURN],
            id="gemini_with_ensure_alternating_roles",
        ),
        pytest.param(
            "gemini/gemini-3.8-flash",
            None,
            {"role": "user", "content": "Go on"},
            {},
            [_HELLO, {"role": "user", "content": "Go on"}],
            id="gemini_with_user_text",
        ),
        pytest.param(
            "gemini/gemini-3.8-flash",
            None,
            {"role": "assistant", "content": "Sure,"},
            {},
            [_HELLO, {"role": "assistant", "content": "Sure,"}],
            id="gemini_with_assistant_prefill",
        ),
        pytest.param("an-unmapped-model", None, {"role": "user"}, {}, [_HELLO], id="unresolvable_provider"),
    ],
)
def test_a_dropped_trailing_user_item_becomes_an_empty_user_turn_only_for_a_gemini_target(
    model: str,
    custom_llm_provider: str | None,
    last_item: dict[str, object],
    extra_kwargs: dict[str, object],
    expected_tail: list[dict[str, object]],
) -> None:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=[{"role": "user", "content": "Hi"}, _HELLO, last_item],
        responses_api_request={},
        custom_llm_provider=custom_llm_provider,
        **extra_kwargs,
    )

    assert [
        {key: message_field(message, key) for key in ("role", "content")} for message in result["messages"][1:]
    ] == expected_tail


@pytest.mark.parametrize(
    ("input_items", "expected_roles"),
    [
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "42"},
                {"role": "user"},
            ],
            ["user", "assistant", "tool"],
            id="after_a_tool_result",
        ),
        pytest.param([{"role": "user", "content": "Hi"}, {"role": "user"}], ["user"], id="after_a_user_message"),
    ],
)
def test_a_dropped_empty_user_item_gets_no_empty_user_turn_for_gemini_when_a_user_side_turn_ends_the_request(
    input_items: list[dict[str, object]], expected_roles: list[str]
) -> None:
    result: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gemini/gemini-3.8-flash",
        input=input_items,
        responses_api_request={},
        custom_llm_provider=None,
    )

    assert [message_field(message, "role") for message in result["messages"]] == expected_roles


@pytest.mark.parametrize("empty_item", [{"role": "user", "content": None}, {"role": "user"}], ids=["null", "missing"])
def test_an_empty_user_item_after_a_previous_response_reaches_gemini_as_an_empty_user_turn(
    empty_item: dict[str, object],
) -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "Hi"}, Message(role="assistant", content="Hello!")],
            litellm_session_id=None,
        )

    bridged: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gemini/gemini-3.8-flash",
        input=[empty_item],
        responses_api_request={"previous_response_id": "resp_earlier"},
        custom_llm_provider=None,
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_earlier",
            litellm_completion_request=bridged,
            instructions=None,
            session_lookup=session_lookup,
        )
    )

    assert [(message_field(message, "role"), message_field(message, "content")) for message in request["messages"]] == [
        ("user", "Hi"),
        ("assistant", "Hello!"),
        ("user", ""),
    ]


_RESUMED_NAMESPACE: Final = "mcp__vault"
_RESUMED_TOOL: Final = "read_the_current_secret_value_from_the_vault_that_this_codex_session_was_given"
_RESUMED_HISTORY: Final = cast(
    ResponseInputParam,
    [
        {"type": "message", "role": "user", "content": "Read the secret"},
        {
            "type": "function_call",
            "call_id": "call_earlier",
            "name": _RESUMED_TOOL,
            "namespace": _RESUMED_NAMESPACE,
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "call_earlier", "output": "s3cr3t"},
        {"type": "message", "role": "user", "content": "Read it again"},
    ],
)


def _replayed_chat_name() -> str:
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="bedrock/us.anthropic.claude-sonnet-5-5",
        input=_RESUMED_HISTORY,
        responses_api_request=cast(ResponsesAPIOptionalRequestParams, {"tools": []}),
        custom_llm_provider="bedrock",
    )
    names: Final = [
        str(call["function"]["name"]) for message in request["messages"] for call in message.get("tool_calls") or ()
    ]
    assert len(names) == 1 and len(names[0]) <= 64, names
    return names[0]


@pytest.mark.parametrize("stream", (False, True), ids=("non_streaming", "streaming"))
def test_a_resumed_turn_that_repeats_a_shortened_call_from_history_gets_the_original_tool_back(stream: bool) -> None:
    """Codex can resume before it lists its MCP tools again, so the earlier call is the only trace of the tool."""
    from unittest.mock import Mock

    from litellm.responses.litellm_completion_transformation.streaming_iterator import (
        LiteLLMCompletionStreamingIterator,
    )

    chat_name: Final = _replayed_chat_name()
    request: Final = cast(ResponsesAPIOptionalRequestParams, {"tools": []})

    if stream:
        wrapper: Final = Mock(spec=litellm.CustomStreamWrapper)
        wrapper.logging_obj = Mock()
        iterator: Final = LiteLLMCompletionStreamingIterator(
            model="bedrock/us.anthropic.claude-sonnet-5-5",
            litellm_custom_stream_wrapper=wrapper,
            request_input=_RESUMED_HISTORY,
            responses_api_request=request,
        )
        iterator._queue_tool_call_delta_events(
            [{"index": 0, "id": "call_again", "function": {"name": chat_name, "arguments": "{}"}}]
        )
        item: Final = iterator._pending_tool_events[0].item
        assert (item.name, item.namespace) == (_RESUMED_TOOL, _RESUMED_NAMESPACE)
        return

    try:
        response: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            request_input=_RESUMED_HISTORY,
            responses_api_request=request,
            chat_completion_response=ModelResponse(
                choices=[
                    Choices(
                        finish_reason="tool_calls",
                        index=0,
                        message=Message(
                            content=None,
                            role="assistant",
                            tool_calls=[
                                ChatCompletionMessageToolCall(
                                    id="call_again", type="function", function=Function(name=chat_name, arguments="{}")
                                )
                            ],
                        ),
                    )
                ],
            ),
        )
    finally:
        TOOL_CALLS_CACHE.delete_cache(key="call_again")
    calls: Final = [item for item in response.output if item.type == "function_call"]
    assert [(call.name, call.namespace) for call in calls] == [(_RESUMED_TOOL, _RESUMED_NAMESPACE)]


_SLICED_RESPONSES_INPUT: Final = cast(
    ResponseInputParam,
    [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "file_data": "data:application/pdf;base64,JVBERg==",
                    "document_metadata": {"start_page": 2, "end_page": 3},
                    "video_metadata": {"start_offset": "1s"},
                },
                {
                    "type": "input_image",
                    "image_url": "data:audio/wav;base64,c291bmQ=",
                    "audio_metadata": {"start_offset": "60s", "end_offset": "90s"},
                },
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": "c291bmQ=",
                        "format": "wav",
                        "audio_metadata": {"start_offset": "60s", "end_offset": "90s"},
                    },
                    "audio_metadata": {"start_offset": "10s", "end_offset": "20s"},
                },
            ],
        }
    ],
)


_VERTEX_GEMINI_ENDPOINTS: Final = (
    pytest.param("1234567890123", "vertex_ai", {"base_model": "vertex_ai/gemini-4-argon"}, True, id="endpoint"),
    pytest.param(
        "1234567890123",
        "vertex_ai",
        {"model_info": {"base_model": "vertex_ai/gemini-4-argon"}},
        True,
        id="endpoint_model_info",
    ),
    pytest.param("1234567890", "vertex_ai", {"api_base": "http://10.96.32.8"}, True, id="private_service_connect"),
)


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "route_params", "keeps_slices"),
    [
        ("gemini-4-argon", "gemini", {}, True),
        ("gemini-4-argon", "vertex_ai", {}, True),
        *_VERTEX_GEMINI_ENDPOINTS,
        ("my-gemini", "litellm_proxy", {}, True),
        ("mistral-large-latest", "mistral", {}, False),
        ("llama-3.3-70b-versatile", "groq", {}, False),
        ("claude-sonnet-5-5", "vertex_ai", {}, False),
    ],
)
def test_responses_bridge_sends_gemini_slice_fields_only_to_gemini_models(
    model: str, custom_llm_provider: str, route_params: dict[str, object], keeps_slices: bool
) -> None:
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=_SLICED_RESPONSES_INPUT,
        responses_api_request={},
        custom_llm_provider=custom_llm_provider,
        **route_params,
    )
    file_part, image_part, audio_part = request["messages"][0]["content"]
    assert file_part["file"]["file_data"] == "data:application/pdf;base64,JVBERg=="
    assert image_part["image_url"]["url"] == "data:audio/wav;base64,c291bmQ="
    assert audio_part["input_audio"]["data"] == "c291bmQ="
    assert (
        "document_metadata" in file_part["file"],
        "video_metadata" in file_part["file"],
        "audio_metadata" in image_part["image_url"],
        "audio_metadata" in audio_part["input_audio"],
        "audio_metadata" in audio_part,
    ) == (keeps_slices,) * 5


_MALFORMED_SLICE_ITEMS: Final = (
    pytest.param(
        {"type": "input_file", "file_data": "data:application/pdf;base64,JVBERg==", "document_metadata": "2-3"},
        id="input_file",
    ),
    pytest.param(
        {"type": "input_image", "image_url": "data:audio/wav;base64,c291bmQ=", "audio_metadata": ["60s"]},
        id="input_image",
    ),
    pytest.param(
        {"type": "input_audio", "input_audio": {"data": "c291bmQ=", "format": "wav", "audio_metadata": "60s"}},
        id="inside-input_audio",
    ),
    pytest.param(
        {"type": "input_audio", "input_audio": {"data": "c291bmQ=", "format": "wav"}, "audio_metadata": "60s"},
        id="beside-input_audio",
    ),
    pytest.param(
        {"type": "input_file", "file_data": "data:application/pdf;base64,JVBERg==", "document_metadata": []},
        id="empty-list-beside-input_file",
    ),
    pytest.param(
        {"type": "input_image", "image_url": {"url": "data:audio/wav;base64,c291bmQ=", "audio_metadata": []}},
        id="empty-list-inside-input_image",
    ),
)
_SLICE_KEYS: Final = frozenset({"video_metadata", "document_metadata", "spreadsheet_metadata", "audio_metadata"})


def _slice_keys_in(part: Mapping[str, object]) -> frozenset[str]:
    nested: Final = [value for value in part.values() if isinstance(value, Mapping)]
    return _SLICE_KEYS.intersection(frozenset(part).union(*nested))


@pytest.mark.parametrize("drop_params", [None, True])
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"), [("claude-sonnet-5-5", "anthropic"), ("mistral-small-latest", "mistral")]
)
@pytest.mark.parametrize("media_item", _MALFORMED_SLICE_ITEMS)
def test_responses_bridge_drops_a_malformed_slice_sent_to_a_model_that_ignores_slices(
    model: str, custom_llm_provider: str, media_item: dict[str, object], drop_params: bool | None
) -> None:
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=cast(ResponseInputParam, [{"role": "user", "content": [media_item]}]),
        responses_api_request={},
        custom_llm_provider=custom_llm_provider,
        drop_params=drop_params,
    )

    assert _slice_keys_in(request["messages"][0]["content"][0]) == frozenset()


@pytest.mark.usefixtures(httpx_transport.__name__)
@respx.mock
@pytest.mark.parametrize("media_item", _MALFORMED_SLICE_ITEMS)
def test_responses_gemini_refuses_a_malformed_slice_unless_drop_params(
    monkeypatch: pytest.MonkeyPatch, media_item: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    gemini: Final = respx.post(url__regex=r"https://generativelanguage\.googleapis\.com/.*:generateContent.*").respond(
        json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1, "totalTokenCount": 10},
        }
    )
    sliced_input: Final = cast(ResponseInputParam, [{"role": "user", "content": [media_item]}])

    with pytest.raises(litellm.BadRequestError, match="must be an object"):
        litellm.responses(model="gemini/gemini-4-argon", input=sliced_input, api_key="gemini-test-key")
    litellm.responses(model="gemini/gemini-4-argon", input=sliced_input, api_key="gemini-test-key", drop_params=True)

    sent_part: Final = json.loads(gemini.calls.last.request.content)["contents"][0]["parts"][0]
    assert ("inline_data" in sent_part, _slice_keys_in(sent_part)) == (True, frozenset())


def test_responses_bridge_media_input_for_github_copilot_starts_no_device_login(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    device_login: Final = respx_mock.post("https://github.com/login/device/code").respond(500)
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gpt-5.5",
        input=_SLICED_RESPONSES_INPUT,
        responses_api_request={},
        custom_llm_provider="github_copilot",
    )

    assert not device_login.called
    assert request["messages"][0]["content"][0]["file"] == {"file_data": "data:application/pdf;base64,JVBERg=="}


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "route_params", "keeps_slices"),
    [
        ("gemini-4-argon", "gemini", {}, True),
        *_VERTEX_GEMINI_ENDPOINTS,
        ("my-gemini", "litellm_proxy", {}, True),
        ("mistral-small-latest", "mistral", {}, False),
        ("gpt-6-luna", "openai", {}, False),
    ],
)
def test_responses_bridge_replays_stored_slices_only_to_gemini_models(
    model: str, custom_llm_provider: str, route_params: dict[str, object], keeps_slices: bool
) -> None:
    stored_media: Final = [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,cG5n", "audio_metadata": {"start_offset": "60s"}},
        },
        {"type": "file", "file": {"file_id": "file-abc", "document_metadata": {"start_page": 2, "end_page": 3}}},
        {
            "type": "input_audio",
            "input_audio": {"data": "c291bmQ=", "format": "wav", "audio_metadata": {"start_offset": "60s"}},
        },
    ]

    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": stored_media}, {"role": "assistant", "content": "Red."}],
            litellm_session_id=None,
        )

    request_input: Final = cast(ResponseInputParam, [{"role": "user", "content": "Say it in capitals."}])
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=request_input,
        responses_api_request={"previous_response_id": "resp_stored"},
        custom_llm_provider=custom_llm_provider,
        **route_params,
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=request_input,
            request_kwargs=route_params,
        )
    )

    image_part, file_part, audio_part = request["messages"][0]["content"]
    assert (image_part["image_url"]["url"], file_part["file"]["file_id"], audio_part["input_audio"]["data"]) == (
        "data:image/png;base64,cG5n",
        "file-abc",
        "c291bmQ=",
    )
    assert (
        "audio_metadata" in image_part["image_url"],
        "document_metadata" in file_part["file"],
        "audio_metadata" in audio_part["input_audio"],
    ) == (keeps_slices,) * 3


def test_responses_bridge_input_file_slices_beside_the_file_data_win_over_the_nested_ones() -> None:
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gemini-4-argon",
        input=cast(
            ResponseInputParam,
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "file": {
                                "file_data": "data:audio/wav;base64,c291bmQ=",
                                "audio_metadata": {"start_offset": "60s"},
                                "video_metadata": {"start_offset": "1s"},
                            },
                            "audio_metadata": {"start_offset": "10s"},
                            "video_metadata": {"start_offset": "2s"},
                        }
                    ],
                }
            ],
        ),
        responses_api_request={},
        custom_llm_provider="gemini",
    )
    file: Final = request["messages"][0]["content"][0]["file"]
    assert (file["audio_metadata"], file["video_metadata"]) == ({"start_offset": "10s"}, {"start_offset": "2s"})


@pytest.mark.parametrize("key", ("video_metadata", "audio_metadata"))
def test_responses_bridge_input_image_empty_nested_slice_keeps_the_slice_beside_it(key: str) -> None:
    request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="gemini-4-argon",
        input=cast(
            ResponseInputParam,
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": {"url": "data:video/mp4;base64,dmlkZW8=", key: {}},
                            key: {"start_offset": "35s"},
                        }
                    ],
                }
            ],
        ),
        responses_api_request={},
        custom_llm_provider="gemini",
    )
    assert request["messages"][0]["content"][0]["image_url"][key] == {"start_offset": "35s"}


@pytest.mark.parametrize(
    ("function", "expected"),
    (
        (Function(name="f", arguments="{}"), "completed"),
        ({"status": "in_progress"}, "in_progress"),
        ({"status": ""}, "completed"),
        ({"status": "not-a-status"}, "not-a-status"),
        ({"status": "incomplete"}, "incomplete"),
        ({}, "completed"),
    ),
)
def test_tool_call_status_passes_the_stored_value_through(function: object, expected: str) -> None:
    assert _tool_call_status(function) == expected


def test_tool_call_status_rejects_a_receiver_without_get() -> None:
    with pytest.raises(AttributeError):
        _tool_call_status(object())


_HEARTBEAT: Final = "<heartbeat>Check my open PRs and report anything new.</heartbeat>"
_WATCH_TURN: Final = (
    {"type": "message", "role": "user", "content": "watch my PRs"},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
)


def _heartbeat_output(call_id: object) -> dict[str, object]:
    return {"type": "function_call_output", "call_id": call_id, "output": _HEARTBEAT}


def _roles_and_texts(messages: Sequence[object]) -> list[tuple[object, str]]:
    def text(content: object) -> str:
        if isinstance(content, str):
            return content
        return "".join(str(message_field(part, "text") or "") for part in content or ())

    return [
        (message_field(message, "role"), text(message_field(message, "content")))
        for message in messages
        if message_field(message, "role") != "system"
    ]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    (
        ("azure_ai/claude-opus-5-5", "azure_ai"),
        ("bedrock/us.anthropic.claude-sonnet-5-5", "bedrock"),
        ("anthropic/claude-opus-5-5", "anthropic"),
    ),
)
@pytest.mark.parametrize(
    ("input_items", "expected"),
    (
        pytest.param(
            [*_WATCH_TURN, _heartbeat_output(None)],
            [("user", "watch my PRs"), ("assistant", "Done."), ("user", _HEARTBEAT)],
            id="null_call_id_after_an_assistant_reply",
        ),
        pytest.param(
            [*_WATCH_TURN, _heartbeat_output("")],
            [("user", "watch my PRs"), ("assistant", "Done."), ("user", _HEARTBEAT)],
            id="empty_call_id_after_an_assistant_reply",
        ),
        pytest.param(
            [*_WATCH_TURN, _heartbeat_output("call_from_an_earlier_session")],
            [("user", "watch my PRs"), ("assistant", "Done."), ("user", _HEARTBEAT)],
            id="call_id_no_call_in_the_request_made",
        ),
        pytest.param([_heartbeat_output(None)], [("user", _HEARTBEAT)], id="only_the_tool_output"),
        pytest.param(
            [
                {"type": "message", "role": "user", "content": "list the files"},
                {"type": "function_call", "call_id": "call_ls", "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_ls", "output": "notes.txt"},
                _heartbeat_output(None),
            ],
            [("user", "list the files"), ("assistant", ""), ("tool", "notes.txt"), ("user", _HEARTBEAT)],
            id="null_call_id_after_an_answered_call",
        ),
    ),
)
def test_a_tool_output_that_answers_no_call_reaches_the_model_as_a_user_turn(
    model: str, custom_llm_provider: str, input_items: list[dict[str, object]], expected: list[tuple[str, str]]
) -> None:
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model,
        input=cast(ResponseInputParam, input_items),
        responses_api_request={"tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}]},
        custom_llm_provider=custom_llm_provider,
    )

    assert _roles_and_texts(chat_request["messages"]) == expected


def test_a_tool_output_with_no_call_id_on_a_stored_follow_up_reaches_the_model_as_a_user_turn() -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "watch my PRs"}, {"role": "assistant", "content": "Done."}],
            litellm_session_id=None,
        )

    input_items: Final = cast(ResponseInputParam, [_heartbeat_output(None)])
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="bedrock/us.anthropic.claude-sonnet-5-5",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_stored"},
        custom_llm_provider="bedrock",
    )

    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    assert _roles_and_texts(request["messages"]) == [
        ("user", "watch my PRs"),
        ("assistant", "Done."),
        ("user", _HEARTBEAT),
    ]


def test_an_unpaired_tool_output_with_a_tool_reference_passes_the_user_message_check_with_the_tool_name_kept() -> None:
    from litellm.utils import validate_chat_completion_user_messages

    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=cast(
            ResponseInputParam,
            [
                *_WATCH_TURN,
                {
                    "type": "function_call_output",
                    "call_id": None,
                    "output": [
                        {"type": "input_text", "text": "Loaded tools:"},
                        {"type": "tool_reference", "tool_name": "get_weather"},
                    ],
                },
            ],
        ),
        responses_api_request={},
        custom_llm_provider="anthropic",
    )

    validate_chat_completion_user_messages(chat_request["messages"])
    assert _roles_and_texts(chat_request["messages"])[-1] == ("user", "Loaded tools:[tool reference: get_weather]")


def _shell_call(call_id: str) -> dict[str, object]:
    return {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": '{"command":"ls"}'}


def _shell_output(call_id: str) -> dict[str, object]:
    return {"type": "function_call_output", "call_id": call_id, "output": f"output of {call_id}"}


def _reasoning(item_id: str) -> dict[str, object]:
    return {"type": "reasoning", "id": item_id, "summary": [{"type": "summary_text", "text": "thinking"}]}


_LIST_FILES: Final = {"type": "message", "role": "user", "content": "list the files"}


@pytest.mark.parametrize(
    ("input_items", "expected"),
    (
        pytest.param(
            [_LIST_FILES, _reasoning("rs_1"), _shell_call("a"), _reasoning("rs_2"), _shell_call("b")]
            + [_shell_output("a"), _shell_output("b")],
            [("tool", "a"), ("tool", "b")],
            id="reasoning_between_two_calls",
        ),
        pytest.param(
            [_LIST_FILES, _shell_call("a"), _reasoning("rs_1"), _shell_output("a")],
            [("tool", "a")],
            id="reasoning_between_a_call_and_its_output",
        ),
        pytest.param(
            [_LIST_FILES, _shell_call("a"), _shell_output("a"), *_WATCH_TURN[1:], _shell_output("a")],
            [("tool", "a"), ("user", None)],
            id="a_second_output_for_a_call_answered_before_a_plain_reply",
        ),
    ),
)
def test_a_tool_output_keeps_its_call_when_reasoning_sits_between_them(
    input_items: list[dict[str, object]], expected: list[tuple[str, str | None]]
) -> None:
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=cast(ResponseInputParam, input_items),
        responses_api_request={},
        custom_llm_provider="anthropic",
    )

    outputs: Final = [
        (message_field(message, "role"), message_field(message, "tool_call_id"))
        for message in chat_request["messages"]
        if message_field(message, "role") in ("tool", "user") and message_field(message, "content") != "list the files"
    ]
    assert outputs == expected


@pytest.mark.parametrize(
    ("input_items", "expected_outputs"),
    (
        pytest.param(
            [_LIST_FILES, _shell_call("a"), _shell_output("stale"), _shell_output("a")],
            [("tool", "output of a"), ("user", "output of stale")],
            id="stale_output_before_the_answer",
        ),
        pytest.param(
            [_LIST_FILES, _shell_call("a"), _heartbeat_output(None), _shell_output("a")],
            [("tool", "output of a"), ("user", _HEARTBEAT)],
            id="heartbeat_before_the_answer",
        ),
        pytest.param(
            [_LIST_FILES, _shell_call("a"), _shell_call("b"), _shell_output("a"), _heartbeat_output(None)]
            + [_shell_output("stale"), _shell_output("b")],
            [("tool", "output of a"), ("tool", "output of b"), ("user", _HEARTBEAT), ("user", "output of stale")],
            id="unpaired_outputs_between_two_answers_keep_their_order",
        ),
        pytest.param(
            [_LIST_FILES, _shell_call("a"), _shell_output("a"), _shell_output("a")],
            [("tool", "output of a"), ("user", "output of a")],
            id="the_same_output_twice",
        ),
    ),
)
def test_an_unpaired_tool_output_reaches_the_model_after_the_tool_results_of_its_turn(
    input_items: list[dict[str, object]], expected_outputs: list[tuple[str, str]]
) -> None:
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=cast(ResponseInputParam, input_items),
        responses_api_request={},
        custom_llm_provider="anthropic",
    )

    assert _roles_and_texts(chat_request["messages"]) == [
        ("user", "list the files"),
        ("assistant", ""),
        *expected_outputs,
    ]


_SHELL_TOOL: Final = {
    "type": "function",
    "name": "shell",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
}
_STORED_SHELL_CALL: Final = {"id": "a", "type": "function", "function": {"name": "shell", "arguments": "{}"}}
_STORED_SHELL_TURN: Final = {"role": "assistant", "content": None, "tool_calls": [_STORED_SHELL_CALL]}


def _stored_tool_output(call_id: str, content: str) -> dict[str, object]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


@pytest.mark.parametrize("worker_cached_the_call", (False, True), ids=("another_worker", "same_worker"))
@pytest.mark.parametrize(
    ("unpaired_item", "unpaired_message", "unpaired_text"),
    (
        pytest.param(
            _shell_output("stale"), _stored_tool_output("stale", "output of stale"), "output of stale", id="stale"
        ),
        pytest.param(_heartbeat_output(None), _stored_tool_output("", _HEARTBEAT), _HEARTBEAT, id="heartbeat"),
    ),
)
@pytest.mark.parametrize("unpaired_turn", ("new_input", "replayed_history"))
def test_an_unpaired_tool_output_on_a_stored_follow_up_reaches_the_model_after_the_answered_call(
    worker_cached_the_call: bool,
    unpaired_item: dict[str, object],
    unpaired_message: dict[str, object],
    unpaired_text: str,
    unpaired_turn: str,
) -> None:
    cached_call_turn: Final = (
        ({"role": "assistant", "tool_calls": [_STORED_SHELL_CALL]},) if worker_cached_the_call else ()
    )
    replayed: Final = unpaired_turn == "replayed_history"
    answered_turn: Final = (
        (
            unpaired_message,
            *cached_call_turn,
            _stored_tool_output("a", "output of a"),
            {"role": "assistant", "content": "Done."},
        )
        if replayed
        else ()
    )

    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "list the files"}, _STORED_SHELL_TURN, *answered_turn],
            litellm_session_id=None,
        )

    input_items: Final = cast(
        ResponseInputParam,
        [{"type": "message", "role": "user", "content": "and now?"}]
        if replayed
        else [unpaired_item, _shell_output("a")],
    )
    if worker_cached_the_call:
        TOOL_CALLS_CACHE.set_cache(key="a", value=_STORED_SHELL_CALL)
    try:
        chat_request: Final = (
            LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
                model="anthropic/claude-opus-5-5",
                input=input_items,
                responses_api_request={"previous_response_id": "resp_stored", "tools": [_SHELL_TOOL]},
                custom_llm_provider="anthropic",
            )
        )
        request: Final = asyncio.run(
            LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
                previous_response_id="resp_stored",
                litellm_completion_request=chat_request,
                instructions=None,
                session_lookup=session_lookup,
                request_input=input_items,
            )
        )
    finally:
        TOOL_CALLS_CACHE.delete_cache(key="a")

    later_turns: Final = [("assistant", "Done."), ("user", "and now?")] if replayed else []
    assert _roles_and_texts(request["messages"]) == [
        ("user", "list the files"),
        ("assistant", ""),
        ("tool", "output of a"),
        ("user", unpaired_text),
        *later_turns,
    ]
    assert [
        [message_field(call, "id") for call in message_field(message, "tool_calls") or ()]
        for message in request["messages"]
        if message_field(message, "role") == "assistant"
    ][0] == ["a"]


def _call_turn(*call_ids: str | None, content: str | None = None, arguments: str = "{}") -> dict[str, object]:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "shell", "arguments": arguments}}
            for call_id in call_ids
        ],
    }


_STALE_OUTPUT: Final = {"role": "tool", "tool_call_id": "stale", "content": "output of stale"}


@pytest.mark.parametrize(
    ("between", "later_turn", "kept"),
    (
        pytest.param((_STALE_OUTPUT,), _call_turn("a"), False, id="repeats_a_call_still_waiting_for_its_output"),
        pytest.param((), _call_turn("a"), False, id="repeats_the_call_right_before_it"),
        pytest.param((_STALE_OUTPUT,), _call_turn("a", "b"), True, id="adds_a_new_call"),
        pytest.param((_STALE_OUTPUT,), _call_turn("a", content="Checking again."), True, id="carries_text"),
        pytest.param((_STALE_OUTPUT,), _call_turn(None), True, id="call_without_an_id"),
        pytest.param((_STALE_OUTPUT,), _call_turn(""), True, id="call_with_an_empty_id"),
        pytest.param(
            (_STALE_OUTPUT, {"role": "assistant", "content": "Still waiting on the listing."}),
            _call_turn("a"),
            True,
            id="repeats_a_call_after_a_new_assistant_turn",
        ),
        pytest.param(
            (
                {"role": "tool", "tool_call_id": "a", "content": "output of a"},
                {"role": "assistant", "content": "Done."},
            ),
            _call_turn("a"),
            False,
            id="repeats_a_call_answered_before_a_text_reply",
        ),
        *(
            pytest.param(
                (
                    {"role": "tool", "tool_call_id": "a", "content": "a is still running"},
                    {"role": "assistant", "content": "I'll check again."},
                    client_input,
                ),
                _call_turn("a"),
                True,
                id=f"calls_again_after_a_text_reply_and_{name}",
            )
            for name, client_input in (
                ("a_developer_message", {"role": "developer", "content": "check a again"}),
                ("a_heartbeat", {"role": "tool", "content": "heartbeat"}),
                ("a_stale_output", _STALE_OUTPUT),
            )
        ),
        pytest.param(
            ({"role": "tool", "tool_call_id": "a", "content": "a is still running"},),
            _call_turn("a"),
            True,
            id="calls_again_right_after_its_output",
        ),
        pytest.param(
            (
                {"role": "tool", "tool_call_id": "a", "content": "a is still running"},
                _call_turn("b"),
                {"role": "tool", "tool_call_id": "b", "content": "waited 30 seconds"},
            ),
            _call_turn("a"),
            True,
            id="calls_again_after_other_calls",
        ),
        pytest.param(
            ({"role": "user", "content": "also check hidden files"},),
            _call_turn("a"),
            True,
            id="repeats_a_call_after_a_user_turn",
        ),
        pytest.param(
            ({"role": "tool", "tool_call_id": "a", "content": "output of a"}, {"role": "user", "content": "again"}),
            _call_turn("a"),
            True,
            id="repeats_an_answered_call_after_a_user_turn",
        ),
        pytest.param(
            (_STALE_OUTPUT,), _call_turn("a", arguments='{"path": "src"}'), True, id="reuses_the_id_for_another_call"
        ),
        pytest.param(
            ({"role": "tool", "tool_call_id": "a", "content": "output of a"},),
            _call_turn("a", arguments='{"path": "src"}'),
            True,
            id="reuses_an_answered_id_for_another_call",
        ),
        pytest.param((_STALE_OUTPUT,), _call_turn("a", arguments="{ }"), False, id="repeats_the_call_reformatted"),
    ),
)
def test_only_an_assistant_turn_that_repeats_tool_calls_still_waiting_for_their_output_is_dropped(
    between: tuple[dict[str, object], ...], later_turn: dict[str, object], kept: bool
) -> None:
    history: Final = (
        {"role": "user", "content": "list the files"},
        _call_turn("a", None, ""),
        *between,
        later_turn,
        {"role": "tool", "tool_call_id": "a", "content": "output of a"},
    )
    expected: Final = history if kept else (*history[:-2], history[-1])
    assert without_repeated_tool_call_turns(history) == expected


def test_every_repeat_of_parallel_calls_still_waiting_for_their_outputs_is_dropped() -> None:
    history: Final = (
        {"role": "user", "content": "list the files"},
        _call_turn("a", "b"),
        _STALE_OUTPUT,
        _call_turn("a"),
        {"role": "tool", "tool_call_id": "a", "content": "output of a"},
        _call_turn("b"),
        {"role": "tool", "tool_call_id": "b", "content": "output of b"},
    )
    assert without_repeated_tool_call_turns(history) == (*history[:3], history[4], history[6])


def test_a_resent_output_replayed_from_the_stored_history_reaches_the_model_as_user_text() -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[
                {"role": "user", "content": "list the files"},
                _STORED_SHELL_TURN,
                _stored_tool_output("a", "output of a"),
                {"role": "assistant", "content": "Done."},
                {"role": "assistant", "tool_calls": [_STORED_SHELL_CALL]},
                _stored_tool_output("a", "output of a"),
                {"role": "assistant", "content": "Already listed."},
            ],
            litellm_session_id=None,
        )

    input_items: Final = cast(ResponseInputParam, [{"type": "message", "role": "user", "content": "and now?"}])
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_stored", "tools": [_SHELL_TOOL]},
        custom_llm_provider="anthropic",
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    assert _roles_and_texts(request["messages"]) == [
        ("user", "list the files"),
        ("assistant", ""),
        ("tool", "output of a"),
        ("assistant", "Done."),
        ("user", "output of a"),
        ("assistant", "Already listed."),
        ("user", "and now?"),
    ]


def test_a_call_resent_after_a_stale_output_in_a_later_tool_round_reaches_the_next_stored_turn_once() -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[
                {"role": "user", "content": "weather in Paris, then Berlin"},
                _call_turn("paris"),
                _stored_tool_output("paris", "Paris is sunny"),
                _call_turn("berlin"),
                _stored_tool_output("stale", "output of stale"),
                _call_turn("berlin"),
                _stored_tool_output("berlin", "Berlin is rainy"),
                {"role": "assistant", "content": "Sunny in Paris, rainy in Berlin."},
            ],
            litellm_session_id=None,
        )

    input_items: Final = cast(ResponseInputParam, [{"type": "message", "role": "user", "content": "and Rome?"}])
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_stored", "tools": [_SHELL_TOOL]},
        custom_llm_provider="anthropic",
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    assert _roles_and_texts(request["messages"]) == [
        ("user", "weather in Paris, then Berlin"),
        ("assistant", ""),
        ("tool", "Paris is sunny"),
        ("assistant", ""),
        ("tool", "Berlin is rainy"),
        ("user", "output of stale"),
        ("assistant", "Sunny in Paris, rainy in Berlin."),
        ("user", "and Rome?"),
    ]
    assert [
        [message_field(call, "id") for call in message_field(message, "tool_calls") or ()]
        for message in request["messages"]
        if message_field(message, "tool_calls")
    ] == [["paris"], ["berlin"]]


def test_a_call_the_model_makes_again_with_the_same_id_keeps_both_outputs_on_a_stored_follow_up() -> None:
    build_call: Final = _call_turn("call_build", arguments='{"build": "42"}')

    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[
                {"role": "user", "content": "wait for build 42"},
                build_call,
                _stored_tool_output("call_build", "running"),
                build_call,
            ],
            litellm_session_id=None,
        )

    input_items: Final = cast(
        ResponseInputParam, [{"type": "function_call_output", "call_id": "call_build", "output": "done"}]
    )
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="oci/cohere.command-a-03-2025",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_stored", "tools": [_SHELL_TOOL]},
        custom_llm_provider="oci",
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    assert _roles_and_texts(request["messages"]) == [
        ("user", "wait for build 42"),
        ("assistant", ""),
        ("tool", "running"),
        ("assistant", ""),
        ("tool", "done"),
    ]


_WEATHER_TOOL: Final = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}


def _weather_tool_call(arguments: str) -> dict[str, object]:
    return {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}


def _weather_call_item(arguments: str) -> dict[str, object]:
    return {"type": "function_call", "call_id": "call_0", "name": "get_weather", "arguments": arguments}


_PARIS: Final = '{"city":"Paris"}'
_BERLIN: Final = '{"city":"Berlin"}'


@pytest.mark.parametrize(
    ("question", "stored_arguments", "arguments"),
    (
        pytest.param("And Berlin?", _PARIS, _BERLIN, id="another_call_after_a_new_question"),
        pytest.param(None, _PARIS, _BERLIN, id="another_call_in_the_same_turn"),
        pytest.param("Paris again?", _PARIS, _PARIS, id="the_same_call_after_a_new_question"),
        pytest.param(None, '{"metric":true}', '{"metric":1}', id="arguments_that_differ_only_in_type"),
    ),
)
def test_a_stored_follow_up_that_reuses_a_call_id_for_a_new_call_reaches_the_model_as_a_tool_call(
    question: str | None, stored_arguments: str, arguments: str
) -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[
                {"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "content": None, "tool_calls": [_weather_tool_call(stored_arguments)]},
                _stored_tool_output("call_0", "sunny, 20C"),
                {"role": "assistant", "content": "Paris is sunny."},
            ],
            litellm_session_id=None,
        )

    question_items: Final = [{"type": "message", "role": "user", "content": question}] if question else []
    input_items: Final = cast(
        ResponseInputParam,
        [
            *question_items,
            _weather_call_item(arguments),
            {"type": "function_call_output", "call_id": "call_0", "output": "cloudy, 12C"},
        ],
    )
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_stored", "tools": [_WEATHER_TOOL]},
        custom_llm_provider="anthropic",
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    messages: Final = request["messages"]
    assert [text for role, text in _roles_and_texts(messages) if role == "tool"] == ["sunny, 20C", "cloudy, 12C"]
    assert [
        [message_field(message_field(call, "function"), "arguments") for call in message_field(message, "tool_calls")]
        for message in messages
        if message_field(message, "tool_calls")
    ] == [[stored_arguments], [arguments]]


@pytest.mark.parametrize(
    "client_input",
    (
        pytest.param(
            {"type": "message", "role": "developer", "content": "The last reading may be stale. Check Paris again."},
            id="after_a_developer_message",
        ),
        pytest.param(
            {"type": "function_call_output", "call_id": "call_stale", "output": "stale output from an earlier run"},
            id="after_a_stale_output",
        ),
    ),
)
def test_a_stored_follow_up_resending_an_answered_call_after_client_input_gets_its_new_output_as_a_tool_result(
    client_input: dict[str, object],
) -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[
                {"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "content": None, "tool_calls": [_weather_tool_call(_PARIS)]},
                _stored_tool_output("call_0", "sunny, 18C"),
                {"role": "assistant", "content": "Paris is sunny, 18C."},
            ],
            litellm_session_id=None,
        )

    input_items: Final = cast(
        ResponseInputParam,
        [
            client_input,
            _weather_call_item(_PARIS),
            {"type": "function_call_output", "call_id": "call_0", "output": "sunny, 19C"},
        ],
    )
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_stored", "tools": [_WEATHER_TOOL]},
        custom_llm_provider="anthropic",
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    messages: Final = request["messages"]
    assert _roles_and_texts(messages)[-1] == ("tool", "sunny, 19C")
    assert [message_field(call, "id") for call in message_field(messages[-2], "tool_calls")] == ["call_0"]


def _parallel_shell_turn_items(call_count: int) -> list[dict[str, object]]:
    call_ids: Final = [f"call_{index}" for index in range(call_count)]
    calls: Final = (
        {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": f'{{"n":{index}}}'}
        for index, call_id in enumerate(call_ids)
    )
    return [{"type": "message", "role": "user", "content": "run them all"}, *calls, *map(_shell_output, call_ids)]


def test_a_large_parallel_tool_batch_pairs_its_outputs_in_memory_that_grows_with_the_batch_not_its_square() -> None:
    input_items: Final = cast(ResponseInputParam, _parallel_shell_turn_items(3000))
    tracemalloc.start()
    try:
        chat_request: Final = (
            LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
                model="anthropic/claude-opus-5-5",
                input=input_items,
                responses_api_request={"tools": [_SHELL_TOOL]},
                custom_llm_provider="anthropic",
            )
        )
        peak: Final = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert [role for role, _ in _roles_and_texts(chat_request["messages"])].count("tool") == 3000
    assert peak < 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _CityCountingItsReads:
    read: Mock

    def __str__(self) -> str:
        return cast(str, self.read())


def _stored_paris_call() -> tuple[dict[str, object], Mock]:
    read: Final = Mock(return_value="Paris")
    arguments: Final = {"city": _CityCountingItsReads(read)}
    return {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}, read


def _stored_history_repeating_a_call(repeats: int) -> tuple[tuple[object, ...], tuple[object, ...], int]:
    stored_call, read = _stored_paris_call()
    history: Final = (
        {"role": "user", "content": "weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [stored_call]},
        _stored_tool_output("call_0", "sunny, 20C"),
        {"role": "assistant", "content": "Paris is sunny."},
        {"role": "assistant", "content": None, "tool_calls": [_weather_tool_call(_PARIS)] * repeats},
        _stored_tool_output("call_0", "sunny, 20C"),
        {"role": "assistant", "content": "Paris is sunny."},
    )
    return history, without_repeated_tool_call_turns(history), read.call_count


def test_a_stored_turn_repeating_a_call_many_times_reads_the_earlier_arguments_as_often_as_one_repeat_does() -> None:
    history_with_one, kept_with_one, reads_for_one = _stored_history_repeating_a_call(1)
    history_with_many, kept_with_many, reads_for_many = _stored_history_repeating_a_call(40)

    assert kept_with_one == (*history_with_one[:4], *history_with_one[5:])
    assert kept_with_many == (*history_with_many[:4], *history_with_many[5:])
    assert reads_for_many == reads_for_one


def _call_id_counting_its_lookups(call_id: str) -> tuple[str, Mock]:
    lookups: Final = Mock()

    class _CallId(str):
        def __hash__(self) -> int:
            lookups()
            return str.__hash__(self)

        def __deepcopy__(self, memo: object) -> "_CallId":
            return self

    return _CallId(call_id), lookups


def _outputs_without_call_ids_after_parallel_calls(call_count: int) -> tuple[list[object], int]:
    first_call_id, lookups = _call_id_counting_its_lookups("call_0")
    call_ids: Final = (first_call_id, *(f"call_{index}" for index in range(1, call_count)))
    calls: Final = [
        {"id": call_id, "type": "function", "function": {"name": "shell", "arguments": "{}"}} for call_id in call_ids
    ]
    messages: Final = [
        {"role": "user", "content": "run them all"},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *({"role": "tool", "content": "done"} for _ in call_ids),
    ]
    fixed: Final = LiteLLMCompletionResponsesConfig._ensure_tool_results_have_corresponding_tool_calls(
        messages=cast(list[AllMessageValues], messages)
    )
    return [message_field(message, "tool_call_id") for message in fixed[2:]], lookups.call_count


def test_tool_outputs_without_call_ids_take_their_calls_in_order_and_look_up_the_first_call_as_often_as_one_does() -> (
    None
):
    call_ids_for_one, lookups_for_one = _outputs_without_call_ids_after_parallel_calls(1)
    call_ids_for_many, lookups_for_many = _outputs_without_call_ids_after_parallel_calls(40)

    assert call_ids_for_one == ["call_0"]
    assert call_ids_for_many == [f"call_{index}" for index in range(40)]
    assert lookups_for_many == lookups_for_one


def test_a_stale_tool_output_after_a_text_answer_reaches_the_model_as_user_text_without_a_made_up_call() -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(
            messages=[{"role": "user", "content": "list the files"}, {"role": "assistant", "content": "Which folder?"}],
            litellm_session_id=None,
        )

    input_items: Final = cast(ResponseInputParam, [_shell_output("stale")])
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-5",
        input=input_items,
        responses_api_request={"previous_response_id": "resp_stored", "tools": [_SHELL_TOOL]},
        custom_llm_provider="anthropic",
    )
    request: Final = asyncio.run(
        LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
            previous_response_id="resp_stored",
            litellm_completion_request=chat_request,
            instructions=None,
            session_lookup=session_lookup,
            request_input=input_items,
        )
    )

    assert _roles_and_texts(request["messages"]) == [
        ("user", "list the files"),
        ("assistant", "Which folder?"),
        ("user", "output of stale"),
    ]
    assert not any(message_field(message, "tool_calls") for message in request["messages"])


_ANSWERED_SHELL_HISTORY: Final = (
    {"role": "user", "content": "list the files"},
    _STORED_SHELL_TURN,
    _stored_tool_output("a", "output of a"),
)


@pytest.mark.parametrize("worker_cached_the_call", (False, True), ids=("another_worker", "same_worker"))
@pytest.mark.parametrize(
    ("history", "input_items"),
    (
        pytest.param(
            (*_ANSWERED_SHELL_HISTORY, {"role": "assistant", "content": "Done."}),
            [_shell_output("a")],
            id="resent_after_the_text_answer",
        ),
        pytest.param(_ANSWERED_SHELL_HISTORY, [_shell_output("a")], id="resent_right_after_the_answered_output"),
        pytest.param(_ANSWERED_SHELL_HISTORY[:2], [_shell_output("a"), _shell_output("a")], id="sent_twice_at_once"),
        pytest.param(
            (
                *_ANSWERED_SHELL_HISTORY,
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "and the hidden files?"},
                {"role": "assistant", "content": "There are none."},
            ),
            [_shell_output("a")],
            id="resent_after_a_later_user_turn",
        ),
    ),
)
def test_a_tool_output_for_a_call_already_answered_reaches_the_model_as_user_text_on_every_worker(
    worker_cached_the_call: bool, history: tuple[dict[str, object], ...], input_items: list[dict[str, object]]
) -> None:
    async def session_lookup(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(messages=list(history), litellm_session_id=None)

    request_input: Final = cast(ResponseInputParam, input_items)
    if worker_cached_the_call:
        TOOL_CALLS_CACHE.set_cache(key="a", value=_STORED_SHELL_CALL)
    try:
        chat_request: Final = (
            LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
                model="anthropic/claude-opus-5-5",
                input=request_input,
                responses_api_request={"previous_response_id": "resp_stored", "tools": [_SHELL_TOOL]},
                custom_llm_provider="anthropic",
            )
        )
        request: Final = asyncio.run(
            LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
                previous_response_id="resp_stored",
                litellm_completion_request=chat_request,
                instructions=None,
                session_lookup=session_lookup,
                request_input=request_input,
            )
        )
    finally:
        TOOL_CALLS_CACHE.delete_cache(key="a")

    messages: Final = request["messages"]
    assert _roles_and_texts(messages)[-1] == ("user", "output of a")
    calls_per_turn: Final = (
        [message_field(call, "id") for call in cast(list[object], message_field(message, "tool_calls") or [])]
        for message in messages
    )
    tool_outputs: Final = [message for message in messages if message_field(message, "role") == "tool"]
    assert list(chain.from_iterable(calls_per_turn)) == ["a"]
    assert [message_field(message, "tool_call_id") for message in tool_outputs] == ["a"]
