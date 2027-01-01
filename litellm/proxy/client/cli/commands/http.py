import json as json_lib
from typing import Final, Protocol

import click
import requests
import rich
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from ...http_client import HTTPClient

_DECODED_JSON: Final = TypeAdapter(object)


class _CliContext(TypedDict):
    base_url: ReadOnly[str]
    api_key: ReadOnly[str | None]


class _CliContextView(Protocol):
    @property
    def obj(self) -> _CliContext: ...


class _JsonBodyView(TypedDict):
    body: ReadOnly[object]


def _cli_context(view: _CliContextView) -> _CliContext:
    return view.obj


def _is_json(text: str) -> bool:
    try:
        json_lib.loads(text)
    except ValueError:
        return False
    return True


@click.group()
def http():
    """Make HTTP requests to the LiteLLM proxy server"""


@http.command()
@click.argument("method")
@click.argument("uri")
@click.option(
    "--data",
    "-d",
    type=str,
    help="Data to send in the request body (as JSON string)",
)
@click.option(
    "--json",
    "-j",
    type=str,
    help="JSON data to send in the request body (as JSON string)",
)
@click.option(
    "--header",
    "-H",
    multiple=True,
    help="HTTP headers in 'key:value' format. Can be specified multiple times.",
)
@click.pass_context
def request(
    ctx: click.Context,
    method: str,
    uri: str,
    data: str | None = None,
    json: str | None = None,
    header: tuple[str, ...] = (),
):
    """Make an HTTP request to the LiteLLM proxy server

    METHOD: HTTP method (GET, POST, PUT, DELETE, etc.)
    URI: URI path (will be appended to base_url)

    Examples:
        litellm http request GET /models
        litellm http request POST /chat/completions -j '{"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}'
        litellm http request GET /health/test_connection -H "X-Custom-Header:value"
    """
    # Parse headers from key:value format
    headers: Final[dict[str, str]] = {}
    for h in header:
        try:
            key, value = h.split(":", 1)
            headers[key.strip()] = value.strip()
        except ValueError:
            raise click.BadParameter(f"Invalid header format: {h}. Expected format: 'key:value'")

    # Parse JSON data if provided
    json_data = None
    if json:
        try:
            json_data = _DECODED_JSON.validate_python(json_lib.loads(json))
        except ValueError as e:
            raise click.BadParameter(f"Invalid JSON format: {e}")

    data_headers: Final = {"Content-Type": "application/json"} if data and _is_json(data) else {}

    client: Final = HTTPClient(_cli_context(ctx)["base_url"], _cli_context(ctx)["api_key"])
    try:
        response: Final[_JsonBodyView] = {
            "body": client.request(
                method=method,
                uri=uri,
                data=data.encode() if data else None,
                json=json_data,
                headers={**data_headers, **headers},
            )
        }
        rich.print_json(data=response["body"])
    except requests.exceptions.HTTPError as e:
        click.echo(f"Error: HTTP {e.response.status_code}", err=True)
        try:
            error_body: Final[_JsonBodyView] = {"body": e.response.json()}
            rich.print_json(data=error_body["body"])
        except json_lib.JSONDecodeError:
            click.echo(e.response.text, err=True)
        raise click.Abort()
