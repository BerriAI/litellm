"""The parallel tool calls case: two tool calls in one reply, each answered with its own result, replayed on every later
turn.

Gemini signs only the first call of a parallel step, so this is the one case that replays a partly signed step."""

from __future__ import annotations

from typing import Final

from e2e_metadata import Capability
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.conversations import (
    PLAIN_CHAT_CLIENT,
    SUITE_TURNS,
    ChatClient,
    Stock,
    Transcript,
    Turn,
    assert_recalls,
    hold_shaped,
    warehouse_named,
)
from model_launch.launch_models import LaunchRoute
from model_launch.legs import Leg, launch
from proxy_client import ProxyClient

CAPABILITIES: Final = (Capability.FUNCTION_CALLING, Capability.PARALLEL_FUNCTION_CALLING, Capability.REASONING)

TURNS: Final = (
    Turn(
        "Think about which two warehouses to compare. Write one sentence with your plan. Then call get_inventory for "
        "Linz and for Graz in the same reply, both calls at once, without waiting for the first result."
    ),
    Turn("Which warehouse has more units? Reply with Graz's count only."),
    SUITE_TURNS[2],
    Turn("Thanks. Now tell me only the number of units get_inventory reported for Linz."),
)

BOTH_WAREHOUSES: Final = frozenset({"Linz", "Graz"})


def _called_both_at_once(transcript: Transcript) -> str | None:
    asked: Final = tuple(warehouse_named(call) for call in transcript.turns[0][0].calls)
    if BOTH_WAREHOUSES <= frozenset(asked):
        return None
    return f"the first reply asked for {asked}, not Linz and Graz at once"


def assert_holds_parallel_calls(
    proxy: ProxyClient,
    resources: ResourceManager,
    sdk: SdkClients,
    model: str,
    provider_route: LaunchRoute,
    leg: Leg,
    chat_client: ChatClient = PLAIN_CHAT_CLIENT,
) -> None:
    deployment: Final = launch(proxy, resources, sdk, model, provider_route)
    transcript: Final = hold_shaped(
        lambda: deployment.hold(leg, TURNS, Stock.distinct(), chat_client=chat_client), _called_both_at_once
    )
    graz: Final = transcript.stock.units["Graz"]
    linz: Final = transcript.stock.units["Linz"]
    assert_recalls(transcript, graz, turn=1)
    assert str(linz) not in transcript.answer_to(1), (
        f"turn 2 asked for Graz's count only and gave Linz's {linz} too, so the two results may have been swapped: "
        f"{transcript.answer_to(1)!r}"
    )
    assert_recalls(transcript, linz)
