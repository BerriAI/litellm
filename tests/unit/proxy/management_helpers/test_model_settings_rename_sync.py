import pytest

from litellm.proxy.management_helpers.model_settings_rename_sync import fallbacks_with_new_name


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        pytest.param(
            {"fallbacks": [{"old": ["backup"]}]},
            {"fallbacks": [{"old": ["backup"]}, {"new": ["backup"]}]},
            id="failing-model",
        ),
        pytest.param(
            {"fallbacks": [{"main": ["old", "backup"]}]},
            {"fallbacks": [{"main": ["old", "new", "backup"]}]},
            id="target-is-tried-after-the-old-name",
        ),
        pytest.param(
            {"fallbacks": [{"main": [{"model": "old", "temperature": 0}]}]},
            {"fallbacks": [{"main": [{"model": "old", "temperature": 0}, {"model": "new", "temperature": 0}]}]},
            id="target-with-parameters",
        ),
        pytest.param(
            {"context_window_fallbacks": [{"old": ["b"]}], "content_policy_fallbacks": [{"a": ["old"]}]},
            {
                "context_window_fallbacks": [{"old": ["b"]}, {"new": ["b"]}],
                "content_policy_fallbacks": [{"a": ["old", "new"]}],
            },
            id="other-fallback-kinds",
        ),
        pytest.param(
            {"num_retries": 3, "fallbacks": [{"old": ["b"]}, {"new": ["old"]}, {"main": ["old"]}]},
            {"num_retries": 3, "fallbacks": [{"old": ["b"]}, {"new": ["old"]}, {"main": ["old", "new"]}]},
            id="new-name-already-has-a-rule",
        ),
        pytest.param(
            {"fallbacks": [{"old": ["new", "backup"]}]},
            {"fallbacks": [{"old": ["new", "backup"]}, {"new": ["backup"]}]},
            id="renamed-onto-its-own-fallback",
        ),
    ],
)
def test_saved_fallbacks_also_name_the_renamed_model(stored: object, expected: object) -> None:
    assert fallbacks_with_new_name(stored, "old", "new") == (expected, True)


@pytest.mark.parametrize(
    "stored",
    [
        None,
        "text",
        {},
        {"num_retries": 3},
        {"fallbacks": None},
        {"fallbacks": [{"older": ["old-2"]}]},
        {"fallbacks": [{"old": ["new"]}]},
        {"fallbacks": [{"main": ["old", "new"]}]},
    ],
)
def test_settings_with_nothing_to_add_are_not_saved_again(stored: object) -> None:
    assert fallbacks_with_new_name(stored, "old", "new") == (None, False)


def test_swapping_two_models_keeps_every_existing_chain_first() -> None:
    stored = {"fallbacks": [{"main": ["prod"]}, {"prod": ["backup"]}]}

    first, _ = fallbacks_with_new_name(stored, "prod", "prod-old")
    second, _ = fallbacks_with_new_name(first, "next", "prod")

    assert first == {"fallbacks": [{"main": ["prod", "prod-old"]}, {"prod": ["backup"]}, {"prod-old": ["backup"]}]}
    assert second is None
