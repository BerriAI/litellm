import pytest

from litellm.proxy.applied_budgets.entities import compound_entity_id


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("a:b", "c"), ("a", "b:c")),
        (("1:a", "b"), ("1", "a:b")),
        (("a", ""), ("", "a")),
    ],
)
def test_members_whose_ids_contain_separators_never_share_an_entity_id(
    first: tuple[str, str], second: tuple[str, str]
) -> None:
    assert compound_entity_id(*first) != compound_entity_id(*second)
