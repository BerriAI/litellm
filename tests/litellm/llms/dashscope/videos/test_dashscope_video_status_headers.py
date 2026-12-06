from litellm.llms.dashscope.videos.transformation import DashScopeVideoConfig
from litellm.types.router import GenericLiteLLMParams


def test_dashscope_video_status_retrieve_strips_async_header():
    config = DashScopeVideoConfig()
    headers = config.validate_environment(
        headers={},
        model="dashscope/wan3.0-video",
        api_key="test-key",
    )
    assert headers.get("X-DashScope-Async") == "enable"

    url, params = config.transform_video_status_retrieve_request(
        video_id="task-123",
        api_base="https://dashscope.aliyuncs.com/api/v1",
        litellm_params=GenericLiteLLMParams(),
        headers=headers,
    )
    assert "X-DashScope-Async" not in headers
    assert "task-123" in url
    assert params == {}
