"""Does perform_redaction leave additional_args.request_str of a no_log_mode redact no-log call in place?"""
import litellm
from litellm.litellm_core_utils.redact_messages import perform_redaction

litellm.no_log_mode = "redact"
details = {
    "litellm_params": {"proxy_server_request": {"body": {"no-log": True, "input": ["PROMPT-MARKER"]}}},
    "additional_args": {
        "complete_input_dict": b'{"inputs": ["PROMPT-MARKER"]}',
        "request_str": 'client.invoke_endpoint(EndpointName=e, Body=f"b\'{\\"inputs\\": [\\"PROMPT-MARKER\\"]}\'")',
    },
    "messages": [{"role": "user", "content": "PROMPT-MARKER"}],
}
perform_redaction(details, result=None)
print("complete_input_dict after:", details["additional_args"]["complete_input_dict"])
print("request_str keeps prompt:", "PROMPT-MARKER" in details["additional_args"]["request_str"])
