from prisma import Prisma

from litellm.proxy.db.prisma_transaction_copy import install_cheap_transaction_copy


def test_transaction_copy_runs_table_actions_on_the_copy_and_leaves_the_parent_alone():
    install_cheap_transaction_copy(Prisma)
    parent = Prisma(use_dotenv=False, datasource={"url": "postgresql://localhost/unused"})
    parent_actions = {name: getattr(parent, name) for name in Prisma.__slots__ if name.startswith("litellm_")}

    transaction = parent._copy()
    transaction._tx_id = "tx-1"

    assert parent_actions, "the generated client exposes no table actions"
    for name, actions in parent_actions.items():
        copied = getattr(transaction, name)
        assert copied._client is transaction, f"{name} would query outside the transaction"
        assert type(copied) is type(actions) and copied._model is actions._model, name
        assert getattr(parent, name) is actions and actions._client is parent, name
    assert parent._tx_id is None
    assert transaction._datasource == parent._datasource
    assert transaction.is_connected() == parent.is_connected()
