# +-----------------------------------------------+
# |                                               |
# |           NOT PROXY BUDGET MANAGER            |
# |  proxy budget manager is in proxy_server.py   |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import json
import os
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain, starmap
from typing import Final, Literal

from pydantic import TypeAdapter

import litellm
from litellm.constants import (
    DAYS_IN_A_MONTH,
    DAYS_IN_A_WEEK,
    DAYS_IN_A_YEAR,
    HOURS_IN_A_DAY,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, subscript
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import ModelResponse

_BUDGET_SERVER_REPLY: Final = TypeAdapter(object)
_MEDIA_SOURCE_KEYS: Final = frozenset({"url", "image_url", "file_data", "data"})


def _is_plain_text(message: Mapping[str, object]) -> bool:
    return isinstance(message.get("content"), str) and not (message.get("tool_calls") or message.get("function_call"))


def _text(message: Mapping[str, object]) -> str:
    return str(message.get("content"))


def _is_remote_source(key: str, value: object) -> bool:
    if isinstance(value, str):
        return key in _MEDIA_SOURCE_KEYS and value.startswith(("http://", "https://"))
    return _has_remote_source(value)


def _has_remote_source(value: object) -> bool:
    mapping: Final = as_str_mapping(value)
    if mapping is None:
        return any(map(_has_remote_source, as_object_list(value) or ()))
    return any(starmap(_is_remote_source, mapping.items()))


def _is_local_media(block: object) -> bool:
    return (as_str_mapping(block) or {}).get("type") != "text" and not _has_remote_source(block)


def _local_media(message: Mapping[str, object]) -> Sequence[object]:
    return tuple(filter(_is_local_media, as_object_list(message.get("content")) or ()))


def _tokens_above_default(model: str, block: object) -> int:
    alone: Final[Sequence[AllMessageValues]] = [{"role": "user", "content": [block]}]  # pyright: ignore[reportAssignmentType]  # any media block
    try:
        return _count_tokens(model, messages=alone) - _count_tokens(
            model, messages=alone, use_default_image_token_count=True
        )
    except ValueError:
        return 0


def _projected_prompt_tokens(model: str, messages: Sequence[AllMessageValues]) -> int:
    if all(map(_is_plain_text, messages)):
        return _count_tokens(model, text="".join(map(_text, messages)))
    media: Final = chain.from_iterable(map(_local_media, messages))
    return _count_tokens(model, messages=messages, use_default_image_token_count=True) + sum(
        _tokens_above_default(model, block) for block in media
    )


def _count_tokens(
    model: str,
    *,
    text: str | None = None,
    messages: Sequence[AllMessageValues] | None = None,
    use_default_image_token_count: bool = False,
) -> int:
    return litellm.token_counter(
        model=model, text=text, messages=messages, use_default_image_token_count=use_default_image_token_count
    )


class BudgetManager:
    def __init__(
        self,
        project_name: str,
        client_type: str = "local",
        api_base: str | None = None,
        headers: dict[str, object] | None = None,  # mutable-ok: dict-typed callees take it
    ):
        self.client_type = client_type
        self.project_name = project_name
        self.api_base = api_base or "https://api.litellm.ai"
        self.headers = headers or {"Content-Type": "application/json"}
        ## load the data or init the initial dictionaries
        self.load_data()

    def print_verbose(self, print_statement: object):
        try:
            if litellm.set_verbose:
                import logging

                logging.info(print_statement)
        except Exception:
            pass

    def load_data(self):
        if self.client_type == "local":
            # Check if user dict file exists
            if os.path.isfile("user_cost.json"):
                # Load the user dict
                with open("user_cost.json", "r") as json_file:
                    self.user_dict = json.load(json_file)
            else:
                self.print_verbose("User Dictionary not found!")
                self.user_dict = {}
            self.print_verbose(f"user dict from local: {self.user_dict}")
        elif self.client_type == "hosted":
            # Load the user_dict from hosted db
            url: Final = self.api_base + "/get_budget"
            data: Final = {"project_name": self.project_name}
            response = litellm.module_level_client.post(url, headers=self.headers, json=data)
            response = response.json()
            if response["status"] == "error":
                self.user_dict = {}  # assume this means the user dict hasn't been stored yet
            else:
                self.user_dict = response["data"]

    def create_budget(
        self,
        total_budget: float,
        user: str,
        duration: Literal["daily", "weekly", "monthly", "yearly"] | None = None,
        created_at: float | None = None,
    ):
        self.user_dict[user] = {"total_budget": total_budget}
        if duration is None:
            return self.user_dict[user]

        created_timestamp: Final = time.time() if created_at is None else created_at
        if duration == "daily":
            duration_in_days = 1
        elif duration == "weekly":
            duration_in_days = DAYS_IN_A_WEEK
        elif duration == "monthly":
            duration_in_days = DAYS_IN_A_MONTH
        elif duration == "yearly":
            duration_in_days = DAYS_IN_A_YEAR
        else:
            raise ValueError("""duration needs to be one of ["daily", "weekly", "monthly", "yearly"]""")
        self.user_dict[user] = {
            "total_budget": total_budget,
            "duration": duration_in_days,
            "created_at": created_timestamp,
            "last_updated_at": created_timestamp,
        }
        self._save_data_thread()  # [Non-Blocking] Update persistent storage without blocking execution
        return self.user_dict[user]

    def projected_cost(self, model: str, messages: Iterable[AllMessageValues], user: str):
        prompt_tokens: Final = _projected_prompt_tokens(model, tuple(messages))
        prompt_cost, _ = litellm.cost_per_token(model=model, prompt_tokens=prompt_tokens, completion_tokens=0)
        current_cost: Final = self.user_dict[user].get("current_cost", 0)
        projected_cost: Final = prompt_cost + current_cost
        return projected_cost

    def get_total_budget(self, user: str):
        return self.user_dict[user]["total_budget"]

    def _cost_and_model(
        self,
        completion_obj: ModelResponse | None,
        model: str | None,
        input_text: str | None,
        output_text: str | None,
    ) -> tuple[float, object]:
        if model and input_text and output_text:
            prompt_tokens: Final = litellm.token_counter(
                model=model, messages=[{"role": "user", "content": input_text}]
            )
            completion_tokens: Final = litellm.token_counter(
                model=model, messages=[{"role": "user", "content": output_text}]
            )
            (
                prompt_tokens_cost_usd_dollar,
                completion_tokens_cost_usd_dollar,
            ) = litellm.cost_per_token(
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            return prompt_tokens_cost_usd_dollar + completion_tokens_cost_usd_dollar, model
        if completion_obj:
            completion_cost: Final = litellm.completion_cost(completion_response=completion_obj)
            return completion_cost, subscript(completion_obj, "model")
        raise ValueError(
            "Either a chat completion object or the text response needs to be passed in. Learn more - https://docs.litellm.ai/docs/budget_manager"
        )

    def update_cost(
        self,
        user: str,
        completion_obj: ModelResponse | None = None,
        model: str | None = None,
        input_text: str | None = None,
        output_text: str | None = None,
    ):
        cost, cost_model = self._cost_and_model(completion_obj, model, input_text, output_text)

        self.user_dict[user]["current_cost"] = cost + self.user_dict[user].get("current_cost", 0)
        if "model_cost" in self.user_dict[user]:
            self.user_dict[user]["model_cost"][cost_model] = cost + self.user_dict[user]["model_cost"].get(
                cost_model, 0
            )
        else:
            self.user_dict[user]["model_cost"] = {cost_model: cost}

        self._save_data_thread()  # [Non-Blocking] Update persistent storage without blocking execution
        return {"user": self.user_dict[user]}

    def get_current_cost(self, user: str):
        return self.user_dict[user].get("current_cost", 0)

    def get_model_cost(self, user: str):
        return self.user_dict[user].get("model_cost", 0)

    def is_valid_user(self, user: str) -> bool:
        return user in self.user_dict

    def get_users(self):
        return list(self.user_dict.keys())

    def reset_cost(self, user: str):
        """
        Reset the tracked spend for a user back to zero.

        Clears both the aggregate ``current_cost`` and the per-model
        ``model_cost`` breakdown stored for the given user.

        Args:
            user: The user identifier whose cost should be reset.

        Returns:
            dict: ``{"user": <updated user record>}`` reflecting the reset state.
        """
        self.user_dict[user]["current_cost"] = 0
        self.user_dict[user]["model_cost"] = {}
        return {"user": self.user_dict[user]}

    def reset_on_duration(self, user: str):
        # Get current and creation time
        last_updated_at: Final = self.user_dict[user]["last_updated_at"]
        current_time: Final = time.time()

        # Convert duration from days to seconds
        duration_in_seconds: Final = self.user_dict[user]["duration"] * HOURS_IN_A_DAY * 60 * 60

        # Check if duration has elapsed
        if current_time - last_updated_at >= duration_in_seconds:
            # Reset cost if duration has elapsed and update the creation time
            self.reset_cost(user)
            self.user_dict[user]["last_updated_at"] = current_time
            self._save_data_thread()  # Save the data

    def update_budget_all_users(self):
        for user in self.get_users():
            if "duration" in self.user_dict[user]:
                self.reset_on_duration(user)

    def _save_data_thread(self):
        thread: Final = threading.Thread(target=self.save_data)  # [Non-Blocking]: saves data without blocking execution
        thread.start()

    def save_data(self):
        if self.client_type == "local":
            import json

            # save the user dict
            with open("user_cost.json", "w") as json_file:
                json.dump(self.user_dict, json_file, indent=4)  # Indent for pretty formatting
            return {"status": "success"}
        elif self.client_type == "hosted":
            url: Final = self.api_base + "/set_budget"
            data: Final[dict[str, object]] = {
                "project_name": self.project_name,
                "user_dict": self.user_dict,
            }
            response: Final = litellm.module_level_client.post(url, headers=self.headers, json=data)
            return _BUDGET_SERVER_REPLY.validate_python(response.json())
