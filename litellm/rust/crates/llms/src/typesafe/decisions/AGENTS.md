# rules

- Speaks the System One wire. OpenAI-format messages become one text state, and with the `typesafe-danger-zone-images: true` header their PNG and JPEG images become assets the state names by a hash of the image
- Assets and box questions are taken only with that header

# references

- `litellm/llms/typesafe/decisions/transformation.py` (`TypeSafeDecisionsConfig`)
