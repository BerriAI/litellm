# litellm/proxy/vector_stores/vector_store_registry.py
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import fields, replace
from datetime import datetime, timezone
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Any,  # noqa: TID251  # untyped non_default_params dict is the only source of the unknown key type
    Final,
    cast,  # noqa: TID251  # untyped non_default_params dict is the only source of the unknown key type
)

from pydantic import ConfigDict, TypeAdapter, ValidationError
from typing_extensions import TypedDict

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import decoded_json_object, remove_items_at_indices
from litellm.repositories.table_repositories import (
    ManagedVectorStoreIndexRepository,
    ManagedVectorStoresRepository,
)
from litellm.types.vector_stores import (
    LiteLLM_ManagedVectorStore,
    LiteLLM_ManagedVectorStoreIndex,
    LiteLLM_ManagedVectorStoreListResponse,
    VectorStoreToolParams,
)

if TYPE_CHECKING:
    from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
    from litellm.proxy.utils import PrismaClient
else:
    PrismaClient = Any

_DB_ROW: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(strict=True, hide_input_in_errors=True))
_VECTOR_STORE_ROWS: Final = TypeAdapter(
    tuple[LiteLLM_ManagedVectorStore, ...], config=ConfigDict(hide_input_in_errors=True)
)
_ITEMS: Final = TypeAdapter(Sequence[object], config=ConfigDict(strict=True))
_TOOL: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(strict=True))
_STORE_ID_ITEMS: Final = TypeAdapter(list[object] | tuple[object, ...], config=ConfigDict(strict=True))


class _ManagedVectorStoreRowFields(TypedDict, total=False, extra_items=object):
    pass


def _row_fields(row: Iterable[tuple[str, object]]) -> Mapping[str, object]:
    return dict(row)


def _named_store_ids(store_ids: object) -> tuple[str, ...]:
    if isinstance(store_ids, str):
        return (store_ids,)
    try:
        items: Final = _STORE_ID_ITEMS.validate_python(store_ids)
    except ValidationError:
        return ()
    return tuple(store_id for store_id in items if isinstance(store_id, str))


def listed_vector_store_ids(store_ids: object) -> tuple[str, ...]:
    return _named_store_ids(store_ids) if isinstance(store_ids, (list, tuple)) else ()


def vector_store_ids_in_tool(tool: object) -> tuple[str, ...]:
    try:
        return _named_store_ids(_TOOL.validate_python(tool).get("vector_store_ids"))
    except ValidationError:
        return ()


class VectorStoreIndexRegistry:
    def __init__(self, vector_store_indexes: list[LiteLLM_ManagedVectorStoreIndex] | None = None):
        self.vector_store_indexes: list[LiteLLM_ManagedVectorStoreIndex] = (
            vector_store_indexes if vector_store_indexes is not None else []
        )

    def get_vector_store_indexes(self) -> list[LiteLLM_ManagedVectorStoreIndex]:
        """
        Returns the vector store indexes
        """
        return self.vector_store_indexes

    def get_vector_store_index_by_name(self, vector_store_index_name: str) -> LiteLLM_ManagedVectorStoreIndex | None:
        """
        Returns the vector store index by name
        """
        for vector_store_index in self.vector_store_indexes:
            if vector_store_index.index_name == vector_store_index_name:
                return vector_store_index
        return None

    def upsert_vector_store_index(self, vector_store_index: LiteLLM_ManagedVectorStoreIndex):
        """
        Adds a vector store index to the registry.

        If it already exists, it will be updated.
        """
        for i, _vector_store_index in enumerate[LiteLLM_ManagedVectorStoreIndex](self.vector_store_indexes):
            if _vector_store_index.index_name == vector_store_index.index_name:
                self.vector_store_indexes[i] = vector_store_index
                return
        self.vector_store_indexes.append(vector_store_index)

    def delete_vector_store_index(self, vector_store_index: str):
        """
        Deletes a vector store index from the registry
        """
        self.vector_store_indexes = [index for index in self.vector_store_indexes if index != vector_store_index]

    def is_vector_store_index(self, vector_store_index_name: str) -> bool:
        """
        Returns True if the vector store index is in the registry
        """
        for vector_store_index in self.vector_store_indexes:
            if vector_store_index.index_name == vector_store_index_name:
                return True
        return False

    #########################################################
    ########### DB management helpers for vector stores ###########
    #########################################################

    @staticmethod
    async def get_vector_store_indexes_from_db(
        prisma_client: PrismaClient | None,
    ) -> list[LiteLLM_ManagedVectorStoreIndex]:
        """
        Get vector stores from the database
        """
        vector_stores_from_db: Final[list[LiteLLM_ManagedVectorStoreIndex]] = []
        if prisma_client is not None:
            _vector_stores_from_db: Final = await ManagedVectorStoreIndexRepository(prisma_client).table.find_many(
                order={"created_at": "desc"},
            )
            for vector_store in _vector_stores_from_db:
                _dict_vector_store = dict(vector_store)
                _litellm_managed_vector_store = LiteLLM_ManagedVectorStoreIndex.model_validate(
                    _DB_ROW.validate_python(_dict_vector_store)
                )
                vector_stores_from_db.append(_litellm_managed_vector_store)
        return vector_stores_from_db

    _get_vector_store_indexes_from_db = get_vector_store_indexes_from_db

    @staticmethod
    async def get_vector_store_indexes_from_db_writer(
        client: "WriterPinnedClient",
    ) -> tuple[LiteLLM_ManagedVectorStoreIndex, ...]:
        rows: Final = await ManagedVectorStoreIndexRepository(client).table.find_many()
        indexes: Final = tuple(VectorStoreIndexRegistry._valid_index_from_db_row(row) for row in rows)
        return tuple(index for index in indexes if index is not None)

    @staticmethod
    def index_from_db_row(row: "Iterable[tuple[str, object]]") -> LiteLLM_ManagedVectorStoreIndex:
        return LiteLLM_ManagedVectorStoreIndex.model_validate(_DB_ROW.validate_python(dict(row)))

    @staticmethod
    def _valid_index_from_db_row(row: "Iterable[tuple[str, object]]") -> LiteLLM_ManagedVectorStoreIndex | None:
        try:
            return VectorStoreIndexRegistry.index_from_db_row(row)
        except ValidationError as e:
            verbose_logger.warning(
                "Skipping a vector store index row that fails validation: %s",
                e.errors(include_url=False, include_context=False, include_input=False),
            )
            return None


class VectorStoreRegistry:
    def __init__(self, vector_stores: list[LiteLLM_ManagedVectorStore] | None = None):
        self.vector_stores: list[LiteLLM_ManagedVectorStore] = vector_stores if vector_stores is not None else []
        self.vector_store_ids_to_vector_store_map: dict[str, LiteLLM_ManagedVectorStore] = {}

    def _extract_tool_params(self, tool: Mapping[str, object]) -> VectorStoreToolParams:
        tool_fields: Final = decoded_json_object(tool)
        return replace(
            VectorStoreToolParams(),
            **{
                field.name: tool_fields[field.name]
                for field in fields(VectorStoreToolParams)
                if field.name in tool_fields
            },
        )

    def get_vector_store_ids_to_run(self, non_default_params: Mapping[str, object], tools: object = None) -> list[str]:
        """
        Returns the vector store ids to run

        vector_store_ids can be provided in two ways:
        """
        vector_store_ids: list[str] = []

        # 1. check if vector_store_ids is provided in the non_default_params
        vector_store_ids_param: Final = non_default_params.get("vector_store_ids")
        if isinstance(vector_store_ids_param, list):
            vector_store_ids.extend(vector_store_ids_param)

        # 2. check if vector_store_ids is provided as a tool in the request
        vector_store_ids = self._get_vector_store_ids_from_tool_calls(tools=tools, vector_store_ids=vector_store_ids)

        return list(dict.fromkeys(vector_store_ids))

    def get_and_pop_recognised_vector_store_tools(
        self,
        tools: list[dict[str, object]] | None = None,
        vector_store_ids: list[str] | None = None,
    ) -> dict[str, VectorStoreToolParams]:
        """
        Returns and pops recognized vector store tools from the tools list.

        Args:
            tools: The tools to extract and remove vector store IDs from
            vector_store_ids: Mutable list to append found vector_store_ids to

        Returns:
            Dict mapping vector_store_id to its extracted tool parameters
        """
        params_by_id: Final[dict[str, VectorStoreToolParams]] = {}

        if not tools:
            return params_by_id

        if vector_store_ids is None:
            vector_store_ids = []

        tools_to_remove: Final[list[int]] = []

        for i, tool in enumerate(tools):
            tool_vector_store_ids = vector_store_ids_in_tool(tool)
            if not tool_vector_store_ids:
                continue

            # Check if all vector_store_ids are recognized in the registry
            recognised = all(
                any(vs.get("vector_store_id") == vs_id for vs in self.vector_stores) for vs_id in tool_vector_store_ids
            )

            if recognised:
                tools_to_remove.append(i)
                vector_store_ids.extend(tool_vector_store_ids)

                # Extract and store params for each vector store
                tool_params = self._extract_tool_params(tool)
                for vs_id in tool_vector_store_ids:
                    params_by_id[vs_id] = tool_params

        # Remove recognized tools from the original list
        remove_items_at_indices(items=tools, indices=tools_to_remove)

        return params_by_id

    def get_vector_store_to_run(
        self, non_default_params: Mapping[str, object], tools: Sequence[Mapping[str, object]] | None = None
    ) -> LiteLLM_ManagedVectorStore | None:
        """
        Returns the vector store to run

         vectore_stores can be run in two ways:
            1. vector_store_ids is provided in the non_default_params
            2. vector_store_ids is provided as a tool in the request


        This will return the first vector store found in the registry.
        """
        vector_store_ids: Final = self.get_vector_store_ids_to_run(non_default_params=non_default_params, tools=tools)

        # check if the vector store ids are in the registry
        if len(vector_store_ids) <= 0:
            return None

        for vector_store_id in vector_store_ids:
            for vector_store in self.vector_stores:
                if vector_store.get("vector_store_id") == vector_store_id:
                    return vector_store
        return None

    def get_litellm_managed_vector_store_from_registry(self, vector_store_id: str) -> LiteLLM_ManagedVectorStore | None:
        """
        Returns the vector store from the registry
        """
        for vector_store in self.vector_stores:
            if vector_store.get("vector_store_id") == vector_store_id:
                return vector_store
        return None

    async def get_litellm_managed_vector_store_from_registry_or_db(
        self, vector_store_id: str, prisma_client: PrismaClient | None = None
    ) -> LiteLLM_ManagedVectorStore | None:
        """
        Returns the vector store from the registry, falling back to database if not found.
        This ensures synchronization across multiple instances.
        """
        # First check in-memory registry
        vector_store: Final = self.get_litellm_managed_vector_store_from_registry(vector_store_id)
        if vector_store is not None:
            return vector_store

        # Fall back to database if not found in memory
        if prisma_client is not None:
            try:
                vector_stores_from_db: Final = await self.get_vector_stores_from_db(prisma_client=prisma_client)
                for db_vector_store in vector_stores_from_db:
                    if db_vector_store.get("vector_store_id") == vector_store_id:
                        # Add to in-memory registry for future use
                        self.add_vector_store_to_registry(vector_store=db_vector_store)
                        return db_vector_store
            except Exception as e:
                verbose_logger.debug("Error fetching vector store from database: %s", e)

        return None

    def get_litellm_managed_vector_store_from_registry_by_name(
        self, vector_store_name: str
    ) -> LiteLLM_ManagedVectorStore | None:
        """
        Returns the vector store from the registry by name
        """
        for vector_store in self.vector_stores:
            if vector_store.get("vector_store_name") == vector_store_name:
                return vector_store
        return None

    def pop_vector_stores_to_run(
        self, non_default_params: MutableMapping[str, object], tools: list[dict[str, object]] | None = None
    ) -> list[LiteLLM_ManagedVectorStore]:
        """
        Pops the vector stores to run with their tool parameters merged.

        Primary function to use for vector store pre call hook.

        Args:
            non_default_params: Parameters dict to pop vector_store_ids from
            tools: Optional list of tools to extract vector store params from

        Returns:
            List of vector stores with tool parameters merged into litellm_params
        """
        # Pop vector_store_ids from params
        vector_store_ids: Final = [*listed_vector_store_ids(non_default_params.pop("vector_store_ids", None))]

        # Extract params from tools and collect IDs
        params_by_id = self.get_and_pop_recognised_vector_store_tools(tools=tools, vector_store_ids=vector_store_ids)

        vector_stores_to_run: Final[list[LiteLLM_ManagedVectorStore]] = []

        for vector_store_id in vector_store_ids:
            for vector_store in self.vector_stores:
                if vector_store.get("vector_store_id") == vector_store_id:
                    # Create a copy to avoid modifying the registry
                    vector_store_copy = vector_store.copy()

                    # Merge tool params if they exist
                    if vector_store_id in params_by_id:
                        existing_params = vector_store_copy.get("litellm_params", {}) or {}
                        tool_params_dict = params_by_id[vector_store_id].to_dict()
                        # Tool params take precedence over existing params
                        tool_params_dict.update(existing_params)
                        vector_store_copy["litellm_params"] = tool_params_dict

                    vector_stores_to_run.append(vector_store_copy)
                    break

        return vector_stores_to_run

    async def pop_vector_stores_to_run_with_db_fallback(
        self,
        non_default_params: MutableMapping[str, object],
        tools: list[dict[str, object]] | None = None,
        prisma_client: PrismaClient | None = None,
    ) -> list[LiteLLM_ManagedVectorStore]:
        """
        Pops the vector stores to run with their tool parameters merged.
        Falls back to database if vector stores are not found in memory.
        This ensures synchronization across multiple instances.

        Primary function to use for vector store pre call hook.

        Args:
            non_default_params: Parameters dict to pop vector_store_ids from
            tools: Optional list of tools to extract vector store params from
            prisma_client: Optional database client for fallback lookup

        Returns:
            List of vector stores with tool parameters merged into litellm_params
        """
        # Pop vector_store_ids from params
        vector_store_ids: Final = [*listed_vector_store_ids(non_default_params.pop("vector_store_ids", None))]

        # Extract params from tools and collect IDs
        params_by_id = self.get_and_pop_recognised_vector_store_tools(tools=tools, vector_store_ids=vector_store_ids)

        vector_stores_to_run: Final[list[LiteLLM_ManagedVectorStore]] = []

        for vector_store_id in vector_store_ids:
            vector_store = None

            # First check in-memory registry
            for vs in self.vector_stores:
                if vs.get("vector_store_id") == vector_store_id:
                    vector_store = vs
                    break

            # Verify vector store still exists in database (if we have DB access)
            # This ensures deleted vector stores are removed from cache
            if vector_store is not None and prisma_client is not None and not vector_store.get("is_config", False):
                try:
                    # Check if it still exists in database
                    db_vector_store = await ManagedVectorStoresRepository(prisma_client).table.find_unique(
                        where=cast(  # cast-ok: every value is already an object, only the popped id is stub-untyped
                            "Mapping[str, object]", {"vector_store_id": vector_store_id}
                        )
                    )
                    if db_vector_store is None:
                        # Vector store was deleted from database, remove from cache
                        verbose_logger.debug(
                            "Vector store %s found in memory but deleted from database, removing from cache",
                            vector_store_id,
                        )
                        self.delete_vector_store_from_registry(vector_store_id=vector_store_id)
                        vector_store = None
                except Exception as e:
                    verbose_logger.debug("Error verifying vector store %s in database: %s", vector_store_id, e)

            # Fall back to database if not found in memory (or was deleted)
            if vector_store is None and prisma_client is not None:
                try:
                    vector_store = await self.get_litellm_managed_vector_store_from_registry_or_db(
                        vector_store_id=vector_store_id, prisma_client=prisma_client
                    )
                except Exception as e:
                    verbose_logger.debug("Error fetching vector store %s from database: %s", vector_store_id, e)

            if vector_store is not None:
                # Create a copy to avoid modifying the registry
                vector_store_copy = vector_store.copy()

                # Merge tool params if they exist
                if vector_store_id in params_by_id:
                    existing_params = vector_store_copy.get("litellm_params", {}) or {}
                    tool_params_dict = params_by_id[vector_store_id].to_dict()
                    # Tool params take precedence over existing params
                    tool_params_dict.update(existing_params)
                    vector_store_copy["litellm_params"] = tool_params_dict

                vector_stores_to_run.append(vector_store_copy)

        return vector_stores_to_run

    def _get_vector_store_ids_from_tool_calls(self, tools: object, vector_store_ids: list[str]) -> list[str]:
        """
        Returns the vector store ids from the tool calls
        """
        try:
            validated_tools: Final = _ITEMS.validate_python(tools)
        except ValidationError:
            return vector_store_ids
        return [*vector_store_ids, *chain.from_iterable(vector_store_ids_in_tool(tool) for tool in validated_tools)]

    def load_vector_stores_from_config(self, vector_stores_config: Sequence[Mapping[str, object]]) -> None:
        loaded: Final = tuple(_configured_vector_store(config) for config in vector_stores_config)
        replaced: Final = frozenset(store.get("vector_store_id") for store in loaded)
        snapshot: Final = (
            *tuple(store for store in self.vector_stores if store.get("vector_store_id") not in replaced),
            *loaded,
        )
        validate_vector_store_fallbacks(loaded)
        self.vector_stores = list(snapshot)

    def list_all_vector_stores(self) -> LiteLLM_ManagedVectorStoreListResponse:
        """
        List all vector stores in the required format

        Returns:
            LiteLLM_ManagedVectorStoreListResponse: A standardized response with vector store data
        """
        # Prepare the response
        response: Final = LiteLLM_ManagedVectorStoreListResponse(
            object="list",
            data=self.vector_stores,
            total_count=len(self.vector_stores),
            current_page=1,
            total_pages=1,
        )

        return response

    def is_config_vector_store(self, vector_store_id: str) -> bool:
        vector_store: Final = self.get_litellm_managed_vector_store_from_registry(vector_store_id=vector_store_id)
        return vector_store is not None and vector_store.get("is_config", False)

    def add_vector_store_to_registry(self, vector_store: LiteLLM_ManagedVectorStore):
        """
        Add a vector store to the registry

        Only add the vector store if it is not already in the registry
        """
        vector_store_id: Final = vector_store.get("vector_store_id")
        for _vector_store in self.vector_stores:
            if _vector_store.get("vector_store_id") == vector_store_id:
                return
        self.vector_stores.append(vector_store)

    def delete_vector_store_from_registry(self, vector_store_id: str):
        """
        Delete a vector store from the registry
        """
        self.vector_stores = [
            vector_store
            for vector_store in self.vector_stores
            if vector_store.get("vector_store_id") != vector_store_id
        ]

    def update_vector_store_in_registry(self, vector_store_id: str, updated_data: LiteLLM_ManagedVectorStore):
        """Update or add a vector store in the registry. Config-defined stores are left untouched"""
        for i, vector_store in enumerate(self.vector_stores):
            if vector_store.get("vector_store_id") == vector_store_id:
                if not vector_store.get("is_config", False):
                    self.vector_stores[i] = updated_data
                return
        self.vector_stores.append(updated_data)

    #########################################################
    ########### DB management helpers for vector stores ###########
    #########################################################

    @staticmethod
    async def get_vector_stores_from_db(
        prisma_client: PrismaClient | None,
    ) -> list[LiteLLM_ManagedVectorStore]:
        """
        Get vector stores from the database
        """
        vector_stores_from_db: Final[list[LiteLLM_ManagedVectorStore]] = []
        if prisma_client is not None:
            _vector_stores_from_db: Final = await ManagedVectorStoresRepository(prisma_client).table.find_many(
                order={"created_at": "desc"},
            )
            for vector_store in _vector_stores_from_db:
                _dict_vector_store = _row_fields(vector_store)
                _litellm_managed_vector_store = LiteLLM_ManagedVectorStore(
                    **_ManagedVectorStoreRowFields(**_dict_vector_store)
                )
                vector_stores_from_db.append(_litellm_managed_vector_store)
        return vector_stores_from_db

    _get_vector_stores_from_db = get_vector_stores_from_db

    @staticmethod
    async def get_vector_stores_by_name_from_db(
        client: "WriterPinnedClient", vector_store_name: str
    ) -> tuple[LiteLLM_ManagedVectorStore, ...]:
        rows: Final = await ManagedVectorStoresRepository(client).table.find_many(
            where={"vector_store_name": vector_store_name},
            order={"created_at": "desc"},
        )
        return _VECTOR_STORE_ROWS.validate_python(tuple(dict(row) for row in rows))

    def get_credentials_for_vector_store(self, vector_store_id: str) -> dict[str, object]:
        """
        Get the credentials for a vector store

        Returns a dictionary of unpacked credentials for the vector store to use for the request
        """
        from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

        for vector_store in self.vector_stores:
            if vector_store.get("vector_store_id") == vector_store_id:
                credentials = vector_store.get("litellm_credential_name")
                if credentials and CredentialAccessor.find_credential(credentials) is None:
                    return {"litellm_credential_name": credentials}
                if credentials:
                    return CredentialAccessor.get_credential_values(credentials)
        return {}


def _configured_vector_store(config: Mapping[str, object]) -> LiteLLM_ManagedVectorStore:
    params: Final = _DB_ROW.validate_python(config.get("litellm_params") or {})
    store_id: Final = params.get("vector_store_id")
    provider: Final = params.get("custom_llm_provider")
    if not isinstance(store_id, str) or not store_id:
        raise ValueError("vector_store_id is required for initializing vector store")
    if not isinstance(provider, str) or not provider:
        raise ValueError("custom_llm_provider is required for initializing vector store")
    return LiteLLM_ManagedVectorStore(
        **_ManagedVectorStoreRowFields(
            vector_store_id=store_id,
            custom_llm_provider=provider,
            litellm_params=dict(params),
            vector_store_name=config.get("vector_store_name"),
            vector_store_description=params.get("vector_store_description"),
            vector_store_metadata=params.get("vector_store_metadata"),
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            is_config=True,
        )
    )


def validate_vector_store_fallbacks(stores: Sequence[LiteLLM_ManagedVectorStore]) -> None:
    from litellm.vector_stores.fallbacks import fallback_ids, targets_for_store

    normalized: Final = tuple(_normalized_fallback_store(store) for store in stores)
    for store in normalized:
        if fallback_ids(store.get("litellm_params") or {}):
            for target in targets_for_store(store, normalized):
                _validate_search_provider(target.provider)


def _validate_search_provider(name: str) -> None:
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    provider_name, separator, api_type = name.partition("/")
    try:
        provider: Final = LlmProviders(provider_name)
    except ValueError as error:
        raise ValueError("Vector store fallback provider is not supported") from error
    if (
        ProviderConfigManager.get_provider_vector_stores_config(
            provider=provider, api_type=api_type if separator else None
        )
        is None
    ):
        raise ValueError("Vector store fallback provider does not support search")


def _normalized_fallback_store(store: LiteLLM_ManagedVectorStore) -> LiteLLM_ManagedVectorStore:
    raw: Final = store.get("litellm_params")
    params: Final = _DB_ROW.validate_json(raw) if isinstance(raw, str) else _DB_ROW.validate_python(raw or {})
    return LiteLLM_ManagedVectorStore(**_ManagedVectorStoreRowFields(**{**store, "litellm_params": dict(params)}))
