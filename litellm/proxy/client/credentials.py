import re
from collections.abc import Mapping
from typing import Any, Final
from urllib.parse import quote

import requests
from pydantic import TypeAdapter

from litellm.models.credentials import (
    ClaudeCodeConnectionRequest,
    ClaudeCodeConnectionResponse,
    UserConnectionPollResponse,
    UserConnectionStartResponse,
)

from .exceptions import UnauthorizedError

_DECODED_JSON: Final = TypeAdapter(object)


_PERCENT_ESCAPE: Final = re.compile(r"%[0-9A-Fa-f]{2}")


def _name_in_path(credential_name: str) -> str:
    every_percent_is_an_escape: Final = len(_PERCENT_ESCAPE.findall(credential_name)) == credential_name.count("%")
    return quote(credential_name, safe="/%" if every_percent_is_an_escape else "/")


class CredentialsManagementClient:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: int = 30, *, strict_transport: bool = False):
        """
        Initialize the CredentialsManagementClient.

        Args:
            base_url (str): The base URL of the LiteLLM proxy server (e.g., "http://localhost:8000")
            api_key (Optional[str]): API key for authentication. If provided, it will be sent as a Bearer token.
            timeout (int): Request timeout in seconds (default: 30)
            strict_transport (bool): Create and update only at base_url itself: fail on a redirect, and reach a
                plain-HTTP base_url without the environment's proxy
        """
        self._strict_transport = strict_transport
        self._base_url = base_url.rstrip("/")  # Remove trailing slash if present
        self._api_key = api_key
        self._timeout = timeout

    def _get_headers(self) -> dict[str, str]:
        """
        Get the headers for API requests, including authorization if api_key is set.

        Returns:
            Dict[str, str]: Headers to use for API requests
        """
        headers: Final = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def list(
        self,
        return_request: bool = False,
    ) -> dict[str, Any] | requests.Request:
        """
        List all credentials.

        Args:
            return_request (bool): If True, returns the prepared request object instead of executing it

        Returns:
            Union[Dict[str, Any], requests.Request]: Either the response from the server or
            a prepared request object if return_request is True

        Raises:
            UnauthorizedError: If the request fails with a 401 status code
            requests.exceptions.RequestException: If the request fails with any other error
        """
        url: Final = f"{self._base_url}/credentials"

        request: Final = requests.Request("GET", url, headers=self._get_headers())

        if return_request:
            return request

        session: Final = requests.Session()
        try:
            response: Final = session.send(request.prepare(), timeout=self._timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                raise UnauthorizedError(e)
            raise

    def create(
        self,
        credential_name: str,
        credential_info: Mapping[str, object],
        credential_values: Mapping[str, object],
        return_request: bool = False,
        display_name: str | None = None,
    ) -> object | requests.Request:
        """
        Create a new credential.

        Args:
            credential_name (str): Name of the credential
            credential_info (Dict[str, Any]): Additional information about the credential
            credential_values (Dict[str, Any]): Values for the credential
            return_request (bool): If True, returns the prepared request object instead of executing it

        Returns:
            Union[Dict[str, Any], requests.Request]: Either the response from the server or
            a prepared request object if return_request is True

        Raises:
            UnauthorizedError: If the request fails with a 401 status code
            requests.exceptions.RequestException: If the request fails with any other error
        """
        url: Final = f"{self._base_url}/credentials"

        data: Final = {
            "credential_name": credential_name,
            "credential_info": credential_info,
            "credential_values": credential_values,
            **({} if display_name is None else {"display_name": display_name}),
        }

        request: Final = requests.Request("POST", url, headers=self._get_headers(), json=data)

        if return_request:
            return request

        return self._send_json(request)

    def delete(
        self,
        credential_name: str,
        return_request: bool = False,
    ) -> object | requests.Request:
        """
        Delete a credential by name.

        Args:
            credential_name (str): Name of the credential to delete
            return_request (bool): If True, returns the prepared request object instead of executing it

        Returns:
            Union[Dict[str, Any], requests.Request]: Either the response from the server or
            a prepared request object if return_request is True

        Raises:
            UnauthorizedError: If the request fails with a 401 status code
            requests.exceptions.RequestException: If the request fails with any other error
        """
        url: Final = f"{self._base_url}/credentials/{_name_in_path(credential_name)}"

        request: Final = requests.Request("DELETE", url, headers=self._get_headers())

        if return_request:
            return request

        session: Final = requests.Session()
        try:
            response: Final = session.send(request.prepare(), timeout=self._timeout)
            response.raise_for_status()
            return _DECODED_JSON.validate_python(response.json())
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                raise UnauthorizedError(e)
            raise

    def update_display_name(
        self,
        credential_name: str,
        display_name: str | None,
        return_request: bool = False,
    ) -> object | requests.Request:
        url: Final = f"{self._base_url}/credentials/{quote(credential_name, safe='')}"
        data: Final[Mapping[str, object]] = {"display_name": display_name, "credential_info": {}}

        request: Final = requests.Request("PATCH", url, headers=self._get_headers(), json=data)

        if return_request:
            return request

        session: Final = requests.Session()
        try:
            response: Final = session.send(request.prepare(), timeout=self._timeout)
            response.raise_for_status()
            return _DECODED_JSON.validate_python(response.json())
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                raise UnauthorizedError(e)
            raise

    def update_values(
        self,
        credential_name: str,
        credential_info: Mapping[str, object],
        credential_values: Mapping[str, object],
    ) -> object:
        """Replace the given info and values of a stored credential, leaving its other fields alone."""
        request: Final = requests.Request(
            "PATCH",
            f"{self._base_url}/credentials/{quote(credential_name, safe='')}",
            headers=self._get_headers(),
            json={"credential_info": credential_info, "credential_values": credential_values},
        )
        return self._send_json(request)

    def get(
        self,
        credential_name: str,
        return_request: bool = False,
    ) -> object | requests.Request:
        """
        Get a credential by name.

        Args:
            credential_name (str): Name of the credential to retrieve
            return_request (bool): If True, returns the prepared request object instead of executing it

        Returns:
            Union[Dict[str, Any], requests.Request]: Either the response from the server or
            a prepared request object if return_request is True

        Raises:
            UnauthorizedError: If the request fails with a 401 status code
            requests.exceptions.RequestException: If the request fails with any other error
        """
        url: Final = f"{self._base_url}/credentials/by_name/{_name_in_path(credential_name)}"

        request: Final = requests.Request("GET", url, headers=self._get_headers())

        if return_request:
            return request

        session: Final = requests.Session()
        try:
            response: Final = session.send(request.prepare(), timeout=self._timeout)
            response.raise_for_status()
            return _DECODED_JSON.validate_python(response.json())
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                raise UnauthorizedError(e)
            raise

    def _session(self) -> requests.Session:
        session: Final = requests.Session()
        if self._strict_transport:
            session.max_redirects = 0
            session.trust_env = not self._base_url.lower().startswith("http://")
        return session

    def _send_json(self, request: requests.Request) -> object:
        try:
            response: Final = self._session().send(request.prepare(), timeout=self._timeout)
            response.raise_for_status()
            return _DECODED_JSON.validate_python(response.json())
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                raise UnauthorizedError(e)
            raise

    def _user_connection_url(self, credential_name: str, action: str) -> str:
        return f"{self._base_url}/credentials/{quote(credential_name, safe='')}/user_connection/{action}"

    def claude_code_connection(self, credential_name: str, body: ClaudeCodeConnectionRequest) -> bool:
        request: Final = requests.Request(
            "POST",
            self._user_connection_url(credential_name, "claude_code"),
            headers=self._get_headers(),
            json=body.model_dump(),
        )
        return ClaudeCodeConnectionResponse.model_validate(self._send_json(request)).connected

    def start_user_connection(self, credential_name: str) -> UserConnectionStartResponse:
        """Start the GitHub device login that connects the calling key's user to a per-user credential."""
        request: Final = requests.Request(
            "POST", self._user_connection_url(credential_name, "start"), headers=self._get_headers()
        )
        return UserConnectionStartResponse.model_validate(self._send_json(request))

    def poll_user_connection(self, credential_name: str, flow_handle: str) -> UserConnectionPollResponse:
        """Check once whether the user approved the device login that ``start_user_connection`` began."""
        request: Final = requests.Request(
            "POST",
            self._user_connection_url(credential_name, "poll"),
            headers=self._get_headers(),
            json={"flow_handle": flow_handle},
        )
        return UserConnectionPollResponse.model_validate(self._send_json(request))
