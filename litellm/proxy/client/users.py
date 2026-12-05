from collections.abc import Iterable, Mapping
from typing import Final

import requests
from pydantic import ConfigDict, TypeAdapter

from litellm.litellm_core_utils.core_helpers import require_get

from .exceptions import NotFoundError, UnauthorizedError

_JSON_VALUE: Final = TypeAdapter(object, config=ConfigDict(strict=True, hide_input_in_errors=True))
_USER_ROWS: Final = TypeAdapter(list[dict[str, object]], config=ConfigDict(strict=True, hide_input_in_errors=True))
_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True, hide_input_in_errors=True))


class UsersManagementClient:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _get_headers(self) -> dict[str, str]:
        headers: Final = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def list_users(
        self, params: Mapping[str, str | bytes | int | float | Iterable[str | bytes | int | float] | None] | None = None
    ) -> list[dict[str, object]]:
        """List users (GET /user/list)"""
        url: Final = f"{self.base_url}/user/list"
        response: Final = requests.get(url, headers=self._get_headers(), params=params, timeout=self.timeout)
        if response.status_code == 401:
            raise UnauthorizedError(response.text)
        response.raise_for_status()
        body: Final = _JSON_VALUE.validate_python(response.json())
        return _USER_ROWS.validate_python(require_get(body).get("users", body))

    def get_user(self, user_id: str | None = None) -> dict[str, object]:
        """Get user info (GET /user/info)"""
        url: Final = f"{self.base_url}/user/info"
        params: Final = {"user_id": user_id} if user_id else {}
        response: Final = requests.get(url, headers=self._get_headers(), params=params, timeout=self.timeout)
        if response.status_code == 401:
            raise UnauthorizedError(response.text)
        if response.status_code == 404:
            raise NotFoundError(response.text)
        response.raise_for_status()
        return _JSON_OBJECT.validate_python(response.json())

    def get_user_v2(self, user_id: str | None = None) -> dict[str, object]:
        """Get user info v2 - lightweight, returns only user object (GET /v2/user/info)"""
        url: Final = f"{self.base_url}/v2/user/info"
        params: Final = {"user_id": user_id} if user_id else {}
        response: Final = requests.get(url, headers=self._get_headers(), params=params, timeout=self.timeout)
        if response.status_code == 401:
            raise UnauthorizedError(response.text)
        if response.status_code == 404:
            raise NotFoundError(response.text)
        response.raise_for_status()
        return _JSON_OBJECT.validate_python(response.json())

    def create_user(self, user_data: Mapping[str, object]) -> dict[str, object]:
        """Create a new user (POST /user/new)"""
        url: Final = f"{self.base_url}/user/new"
        response: Final = requests.post(url, headers=self._get_headers(), json=user_data, timeout=self.timeout)
        if response.status_code == 401:
            raise UnauthorizedError(response.text)
        response.raise_for_status()
        return _JSON_OBJECT.validate_python(response.json())

    def delete_user(self, user_ids: list[str]) -> object:
        """Delete users (POST /user/delete)"""
        url: Final = f"{self.base_url}/user/delete"
        response: Final = requests.post(
            url, headers=self._get_headers(), json={"user_ids": user_ids}, timeout=self.timeout
        )
        if response.status_code == 401:
            raise UnauthorizedError(response.text)
        response.raise_for_status()
        return _JSON_VALUE.validate_python(response.json())
