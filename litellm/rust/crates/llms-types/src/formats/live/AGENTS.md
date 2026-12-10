# rules

- The Live contract follows OpenAI's `/v1/live/sessions` WebSocket protocol, which Azure OpenAI serves at `/openai/v1/live/sessions`
- A proxy reads only the frames it acts on: the client's first `session.start` and its `session.close`, and the server frames that meter a session. Every other frame is relayed as the text the peer sent and never decoded into a type
- `SessionStart` keeps every field the client sent, so the start frame reaches the provider with only its model replaced. Choosing that model belongs in `llms/src/<provider>/live/`
- `MeteredEvent` keeps only the fields billing reads. A metered field the provider sent in a shape we cannot read is dropped from the event instead of dropping the event, as the Python relay did

# references

- https://developers.openai.com/api/reference/resources/live
