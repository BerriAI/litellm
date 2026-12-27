import os
import sys
import traceback

# this file is to test litellm/proxy

sys.path.insert(0, os.path.abspath("../.."))  # Adds the parent directory to the system path

import inspect
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm._logging import sanitize_verbose_output
from litellm.integrations.custom_logger import CustomLogger

_ATTRIBUTE_VALUE: Final = TypeAdapter(object)


# This file includes the custom callbacks for LiteLLM Proxy
# Once defined, these can be passed in proxy_config.yaml
def print_verbose(print_statement: object):
    if litellm.set_verbose:
        print(sanitize_verbose_output(print_statement))  # noqa


class MyCustomHandler(CustomLogger):
    def __init__(self):
        blue_color_code: Final = "\033[94m"
        reset_color_code: Final = "\033[0m"
        print_verbose(f"{blue_color_code}Initialized LiteLLM custom logger{reset_color_code}")
        try:
            print_verbose("Logger Initialized with following methods:")
            methods: Final = [
                method
                for method in dir(self)
                if inspect.ismethod(_ATTRIBUTE_VALUE.validate_python(getattr(self, method)))
            ]

            # Pretty print_verbose the methods
            for method in methods:
                print_verbose(f" - {method}")
        except Exception:
            pass

    def log_pre_api_call(self, model: object, messages: object, kwargs: object):
        print_verbose("Pre-API Call")

    def log_post_api_call(self, kwargs: object, response_obj: object, start_time: object, end_time: object):
        print_verbose("Post-API Call")

    def log_stream_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object):
        print_verbose("On Stream")

    def log_success_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object):
        print_verbose("On Success!")

    async def async_log_success_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object):
        print_verbose("On Async Success!")
        response_cost: Final = litellm.completion_cost(completion_response=response_obj)
        assert response_cost > 0.0
        return

    async def async_log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object):
        try:
            print_verbose("On Async Failure !")
        except Exception as e:
            print_verbose(f"Exception: {e}")


proxy_handler_instance: Final = MyCustomHandler()


# need to set litellm.callbacks = [customHandler] # on the proxy

# litellm.success_callback = [async_on_succes_logger]
