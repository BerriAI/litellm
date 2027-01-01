"""Tag and discover artifacts across the MCP and REST APIs."""

from collections.abc import Mapping
from typing import Final

from integration._support.client import JSON_OBJECT, Gateway, list_value, object_value, string_value
from integration._support.mcp import McpCaller
from integration.mcp import test_artifact_files
from pydantic import JsonValue

_TARGET: Final = {"litellm_tool_target": "litellm_artifacts"}
artifact_gateway: Final = test_artifact_files.artifact_gateway


def _artifact_result(caller: McpCaller, name: str, arguments: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    reply: Final = caller.call(name, {**_TARGET, **arguments})
    assert reply.ok and reply.text, reply.raw
    return JSON_OBJECT.validate_json(reply.text)


def _artifact_ids(page: Mapping[str, JsonValue]) -> tuple[str, ...]:
    return tuple(string_value(object_value(row)["artifact_id"]) for row in list_value(page["artifacts"]))


def _artifact_tags(artifact: Mapping[str, JsonValue]) -> tuple[str, ...]:
    return tuple(sorted(string_value(tag) for tag in list_value(artifact["tags"])))


def test_mcp_publishes_and_finds_artifacts_with_all_requested_tags(artifact_gateway: Gateway) -> None:
    with artifact_gateway.scenario() as scenario:
        owner: Final = scenario.user()
        caller: Final = McpCaller(artifact_gateway, scenario.key(user_id=owner), "mcp")
        page: Final = {"format": "markdown", "content": "# Report", "title": "Sweep report"}
        old: Final = _artifact_result(caller, "litellm_publish_artifact", page)
        search: Final = {"scope": "accessible", "title": "Sweep report", "owner": owner}
        assert _artifact_ids(_artifact_result(caller, "litellm_find_artifacts", search)) == (old["artifact_id"],)

        daily: Final = _artifact_result(caller, "litellm_publish_artifact", {**page, "tags": ["sweep"]})
        two_tags: Final = _artifact_result(
            caller, "litellm_publish_artifact", {**page, "tags": [" Sweep ", "sweep", "Straße", "STRASSE"]}
        )
        two_tag_id: Final = string_value(two_tags["artifact_id"])
        assert _artifact_tags(two_tags) == ("strasse", "sweep")
        for tool in ("litellm_list_artifacts", "litellm_find_artifacts"):
            criteria: Final = search if tool == "litellm_find_artifacts" else {}
            matches: Final = _artifact_result(caller, tool, {**criteria, "tags": ["SWEEP", "straße"]})
            assert _artifact_ids(matches) == (two_tag_id,)
            (result,) = list_value(matches["artifacts"])
            assert _artifact_tags(object_value(result)) == ("strasse", "sweep")
            sweep: Final = _artifact_result(caller, tool, {**criteria, "tags": ["sweep"]})
            assert set(_artifact_ids(sweep)) == {daily["artifact_id"], two_tag_id}

        republished: Final = _artifact_result(caller, "litellm_publish_artifact", {**page, "artifact_id": two_tag_id})
        assert republished["tags"] == two_tags["tags"]
        cleared: Final = _artifact_result(
            caller, "litellm_publish_artifact", {**page, "artifact_id": two_tag_id, "tags": []}
        )
        assert cleared["tags"] == []
        assert _artifact_ids(_artifact_result(caller, "litellm_find_artifacts", {**search, "tags": ["strasse"]})) == ()


def test_rest_tag_edits_respect_visibility_and_filter_before_offset(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        owner_key: Final = scenario.key(user_id=scenario.user())
        viewer: Final = scenario.user()
        viewer_key: Final = scenario.key(user_id=viewer)
        caller: Final = McpCaller(gateway, owner_key, "mcp")
        reader: Final = McpCaller(gateway, viewer_key, "mcp")
        page: Final = {"format": "markdown", "content": "# Report", "title": "Deployment report"}
        private: Final = _artifact_result(caller, "litellm_publish_artifact", page)
        invited: Final = _artifact_result(caller, "litellm_publish_artifact", {**page, "share_with": [viewer]})
        for artifact in (private, invited):
            route: Final = f"/artifact/{artifact['artifact_id']}"
            tagged: Final = gateway.request("PATCH", route, {"tags": ["ops", "Weekly"]}, key=owner_key)
            assert tagged.status_code == 200, tagged.text
            assert _artifact_tags(JSON_OBJECT.validate_json(tagged.content)) == ("ops", "weekly")

        other: Final = _artifact_result(caller, "litellm_publish_artifact", page)
        available: Final = gateway.request("GET", "/artifact/list?search=Deployment", key=owner_key)
        assert available.status_code == 200, available.text
        assert _artifact_ids(available.json()) == (other["artifact_id"], invited["artifact_id"], private["artifact_id"])
        second: Final = gateway.request(
            "GET", "/artifact/list?search=Deployment&tags=OPS&tags=weekly&offset=1", key=owner_key
        )
        assert second.status_code == 200, second.text
        assert _artifact_ids(second.json()) == (private["artifact_id"],)

        share_path: Final = f"/artifact/{invited['artifact_id']}"
        denied: Final = gateway.request("PATCH", share_path, {"tags": []}, key=viewer_key)
        assert denied.status_code == 404, denied.text
        visible: Final = gateway.request("GET", "/artifact/list?scope=shared&tags=weekly", key=viewer_key)
        assert visible.status_code == 200, visible.text
        assert _artifact_ids(visible.json()) == (invited["artifact_id"],)
        shared: Final = _artifact_result(reader, "litellm_list_artifacts", {"scope": "shared", "tags": ["ops"]})
        assert _artifact_ids(shared) == (invited["artifact_id"],)

        invalid: Final = gateway.request("PATCH", share_path, {"tags": [" \t"]}, key=owner_key)
        assert invalid.status_code == 422, invalid.text
        reread: Final = gateway.request("GET", share_path, key=viewer_key)
        assert reread.status_code == 200 and reread.json()["tags"] == ["ops", "weekly"], reread.text

        cleared: Final = gateway.request("PATCH", share_path, {"tags": []}, key=owner_key)
        assert cleared.status_code == 200 and cleared.json()["tags"] == [], cleared.text
        opened: Final = gateway.request("GET", share_path, key=viewer_key)
        assert opened.status_code == 200, opened.text
        assert opened.json()["source"] == {"format": "markdown", "content": "# Report"}

        public: Final = gateway.request("PATCH", share_path, {"visibility": "public", "tags": ["ops"]}, key=owner_key)
        assert public.status_code == 200 and public.json()["tags"] == ["ops"], public.text
        anonymous: Final = gateway.client.get("/public/artifact", params={"artifact_id": invited["artifact_id"]})
        assert anonymous.status_code == 200 and anonymous.json()["source"] == opened.json()["source"], anonymous.text
        assert "tags" not in anonymous.json()
