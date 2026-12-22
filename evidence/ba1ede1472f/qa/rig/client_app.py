"""An OpenTelemetry-instrumented client app: it has its own span and Baggage and calls the proxy with the OpenAI SDK,
propagating both with the standard W3C propagators. Prints what the app saw."""
import os, sys
from opentelemetry import baggage, context, propagate, trace
from opentelemetry.sdk.trace import TracerProvider
from openai import OpenAI

trace.set_tracer_provider(TracerProvider())
tracer = trace.get_tracer("client-app")
token = context.attach(baggage.set_baggage("session.id", "sess-from-caller-" + sys.argv[2],
                       baggage.set_baggage("user.id", "user-from-caller", baggage.set_baggage("litellm.team.id", "team-from-caller"))))
with tracer.start_as_current_span("client-app request") as span:
    headers = {}
    propagate.inject(headers)
    print("app trace id:      ", format(span.get_span_context().trace_id, "032x"))
    print("sent traceparent:  ", headers["traceparent"])
    print("sent baggage:      ", headers["baggage"])
    raw = OpenAI(api_key=os.environ["VKEY"], base_url=sys.argv[1] + "/v1").chat.completions.with_raw_response.create(
        model="gpt-nano", max_tokens=16, user="enduser-" + sys.argv[2],
        messages=[{"role": "user", "content": "Say ok."}], extra_headers=headers)
    print("status:            ", raw.http_response.status_code)
    print("traceresponse:     ", raw.headers.get("traceresponse"))
    print("x-litellm-call-id: ", raw.headers.get("x-litellm-call-id"))
    print("answer:            ", raw.parse().choices[0].message.content)
context.detach(token)
