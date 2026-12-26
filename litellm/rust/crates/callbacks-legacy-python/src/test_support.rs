use std::ffi::CStr;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::{LegacyLogging, PublicCall};

/// The parameters of every `callbacks_legacy_python` function, as the real module declares them.
/// `tests/unit/rust_bridge/host/test_callbacks_legacy_python.py` pins this file to the Python
/// signatures, and [`namespace`] binds every fake call against it.
pub(crate) const PYTHON_CONTRACT: &str = include_str!("../python_contract.json");

/// Stand-ins for `callbacks_legacy_python`, the only Python module the crate calls. Tests
/// share one interpreter and run concurrently, so each fake is installed idempotently and
/// forwards to the per-test `StubLogger` it is handed (directly, or as `kwargs['logger']`).
/// Every fake is bound against the contract first, so a call the real module would reject
/// fails here too.
const STUBS: &CStr = c"
import contextvars
import inspect
import json
import sys
import traceback
import types

for name in ('litellm', 'litellm.rust_bridge', 'litellm.rust_bridge.host', 'litellm.rust_bridge.host.callbacks_legacy_python'):
    sys.modules.setdefault(name, types.ModuleType(name))

legacy = sys.modules['litellm.rust_bridge.host.callbacks_legacy_python']
CONTRACT = json.loads(python_contract)


def contracted(name, fake):
    signature = inspect.Signature(
        [inspect.Parameter(parameter, inspect.Parameter.POSITIONAL_OR_KEYWORD) for parameter in CONTRACT[name]]
    )

    def checked(*args, **kwargs):
        signature.bind(*args, **kwargs)
        return fake(*args, **kwargs)

    return checked


if not hasattr(legacy, 'is_internal'):
    legacy.is_internal = contextvars.ContextVar('is_internal_call', default=False)

def setup(call_type, args, kwargs, start, asynchronous):
    logger = kwargs['logger_factory'](kwargs) if 'logger_factory' in kwargs else kwargs['logger']
    logger.setup_call_type = call_type
    return types.SimpleNamespace(logger=logger, kwargs=kwargs)


FAKES = {
    'setup': setup,
    'finalize': lambda response, logger, kwargs, start, end, cache_hit: logger.record('finalize', response),
    'update_logging': lambda logger, kwargs, model, optional_params, litellm_params, provider: logger.update_from_kwargs(
        kwargs=kwargs,
        model=model,
        optional_params=optional_params,
        litellm_params=litellm_params,
        custom_llm_provider=provider,
    ),
    'pre_call': lambda logger, input, api_key, additional_args: logger.pre_call(input, api_key, additional_args),
    'messages_input_order': lambda body, kwargs: tuple(body),
    'post_call': lambda logger, original_response, api_key, additional_args: logger.post_call(
        original_response, api_key, additional_args
    ),
    'record_response': lambda logger, status, headers, body, streamed, sent: logger.model_call_details.update(
        response_headers=dict(headers)
    ),
    'record_route_cost': lambda logger, receipt, service_tier, data_residency, vertex_location, usage: logger.record(
        'record_route_cost',
        None
        if receipt is None
        else (receipt.total, receipt.prompt_cost, service_tier, data_residency, vertex_location, usage),
    ),
    'retried_request': lambda logger, logged_body, body, reasons, recovered_error=None: (
        logger.record('retried_request', (logged_body, body, reasons, recovered_error)),
        'awaitable',
    )[1],
    'record_api_window': lambda logger, start, end: logger.model_call_details.update(
        llm_api_duration_ms=(end - start) * 1000
    ),
    'times_provider_exchange': lambda client, timeout: client is None,
    'defers_async_logging': lambda logger: bool(getattr(logger, '_defer_async_logging', False)),
    'claim_async_success_log': lambda logger: logger.claim_async_success_log(),
    'defer_success': lambda logger, pending, response, start, end: (
        setattr(logger, 'deferred_success_result', (response, start, end)),
        setattr(logger, 'enqueue_deferred_logging', pending),
    ),
    'sync_success_for_async_call': lambda logger, response, start, end: logger.handle_sync_success_callbacks_for_async_calls(
        response, start, end
    ),
    'failure_handler': lambda logger, error, start, end, asynchronous: (
        logger.async_failure_handler if asynchronous else logger.failure_handler
    )(error, ''.join(traceback.format_exception(error)), start, end),
    'submit_success': lambda logger, response, start, end: logger.record('submit', (response, start, end)),
    'async_success_handler': lambda logger, response, start, end: logger.async_success_handler(response, start, end),
    'cache_hit_success': lambda logger, response, start, end: logger.record('cache_hit_success', response),
    'mark_async_success_enqueued': lambda logger: logger.record('mark_async_success_enqueued', None),
    'enqueue_logging': lambda coroutine: coroutine.enqueue(),
    'restore_context': lambda logger: logger.record('restore', None),
    'custom_pricing_fields': lambda: ('ocr_cost_per_page',),
    'is_internal_call': lambda: legacy.is_internal.get(),
    'before_deployment_call': lambda kwargs, call_type: kwargs['logger'].hook('pre', kwargs, call_type),
    'after_deployment_success': lambda kwargs, response, call_type: kwargs['logger'].hook(
        'success', response, call_type
    ),
    'after_deployment_failure': lambda kwargs, error, call_type: kwargs['logger'].hook('failure', error, call_type),
    'stream_opened': lambda logger, head, keeps_requested: logger.record('stream_opened', head),
    'stamp_stream_head': lambda head, logger, kwargs, start, end, cache_hit: logger.record('stamp_stream_head', head),
    'stream_success': lambda logger, url_route, endpoint_type, request_body, chunks, start, end, first_chunk, stream_teardown: logger.record(
        'stream_success', list(chunks)
    ),
    'stream_failure': lambda logger, endpoint_type, request_body, chunks, error, head, detached: logger.record('stream_failure', error),
}
assert FAKES.keys() == CONTRACT.keys(), sorted(FAKES.keys() ^ CONTRACT.keys())
for name, fake in FAKES.items():
    setattr(legacy, name, contracted(name, fake))


unraisable = sys.modules.setdefault(
    'litellm_test_unraisable', types.ModuleType('litellm_test_unraisable')
)
if not hasattr(unraisable, 'events'):
    unraisable.events = []
    sys.unraisablehook = lambda event: unraisable.events.append((event.object, event.exc_value))


def unraisable_from(owner):
    return [error for source, error in unraisable.events if source is owner]


class StubCoroutine:
    def __init__(self, logger):
        self.logger = logger

    def enqueue(self):
        self.logger.record('enqueued', None)
        self.logger.on_enqueue(self)

    def close(self):
        self.logger.record('closed', None)


class StubLogger:
    def __init__(self):
        self.calls = []
        self.model_call_details = {}
        self.hooks = {}
        self.on_enqueue = lambda coroutine: None

    def record(self, name, value):
        self.calls.append((name, value))

    def names(self):
        return [name for name, _ in self.calls]

    def hook(self, phase, value, call_type):
        self.record(phase + '_hook', call_type)
        return self.hooks.get(phase, lambda value: 'awaitable')(value)

    def failure_handler(self, error, trace, start, end):
        self.record('failure_handler', error)

    def async_failure_handler(self, error, trace, start, end):
        self.record('async_failure_handler', error)
        return 'awaitable'

    def success_handler(self, response, start, end):
        self.record('success_handler', response)

    def async_success_handler(self, response, start, end):
        self.record('async_success_handler', response)
        return StubCoroutine(self)

    def claim_async_success_log(self):
        claimed, self.claimed = getattr(self, 'claimed', False), True
        return not claimed

    def handle_sync_success_callbacks_for_async_calls(self, response, start, end):
        self.record('sync_success_for_async_call', response)


logger = StubLogger()
";

/// A namespace with the stubs, `StubLogger` and a fresh `logger`, after `script` ran in it.
pub(crate) fn namespace<'py>(py: Python<'py>, script: &CStr) -> Bound<'py, PyDict> {
    let locals = PyDict::new(py);
    locals.set_item("python_contract", PYTHON_CONTRACT).unwrap();
    py.run(STUBS, Some(&locals), Some(&locals)).unwrap();
    py.run(script, Some(&locals), Some(&locals)).unwrap();
    locals
}

pub(crate) fn run(py: Python<'_>, locals: &Bound<'_, PyDict>, code: &CStr) {
    py.run(code, Some(locals), Some(locals)).unwrap();
}

pub(crate) fn local<'py>(locals: &Bound<'py, PyDict>, name: &str) -> Bound<'py, PyAny> {
    locals.get_item(name).unwrap().unwrap()
}

pub(crate) fn local_dict<'py>(locals: &Bound<'py, PyDict>, name: &str) -> Bound<'py, PyDict> {
    local(locals, name).cast_into().unwrap()
}

/// A legacy call over the namespace's `kwargs` and `bound` dicts, each empty when absent.
pub(crate) fn legacy_call(
    py: Python<'_>,
    locals: &Bound<'_, PyDict>,
    asynchronous: bool,
) -> LegacyLogging {
    let dict = |name: &str| {
        locals
            .get_item(name)
            .unwrap()
            .map(|value| value.cast_into::<PyDict>().unwrap())
            .unwrap_or_else(|| PyDict::new(py))
    };
    let call = PublicCall::capture(&dict("bound"), &PyTuple::empty(py), &dict("kwargs")).unwrap();
    LegacyLogging::new(py, crate::LoggingOperation::Ocr, call, asynchronous)
}
