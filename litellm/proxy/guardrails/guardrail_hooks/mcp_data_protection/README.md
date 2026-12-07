# MCP data protection

Apply this policy to MCP tool arguments before execution and to tool results before
they reach the client. The same guardrail can run at both points.

```yaml
guardrails:
  - guardrail_name: mcp-protection
    litellm_params:
      guardrail: mcp_data_protection
      mode: [pre_mcp_call, post_mcp_call]
      default_on: true
      allowed_domains: [files.example.com]
      blocked_domains: [public.files.example.com]
      block_inline_files: false
      scanner_api_base: https://scanner.example.com/scan
      quarantine_webhook_url: https://review.example.com/quarantine
      scanner_fail_closed: true
      timeout: 5
```

Domain rules match exact hosts and their subdomains, ignoring case and a final
DNS dot. Block rules take precedence. An omitted allowlist permits any host
that is not blocked, and an empty allowlist permits none. The policy checks
HTTP(S) URLs in strings and bare hosts in `domain`, `host`, or `hostname`
fields. It recognizes data URIs and string fields named `base64`,
`file_base64`, `file_data`, `content_base64`, or `data_base64` as inline files.
Tool output inspection covers text, JSON objects or arrays in text blocks, and
`structuredContent`.

If configured, the scanner gets an HTTP POST with JSON of the following form.
LiteLLM never fetches the extracted URLs itself.

```json
{
  "urls": ["https://files.example.com/report"],
  "files": [{"encoding": "base64", "data": "YWJj"}]
}
```

For `data_uri` encoding, `data` is the original URI. The scanner returns a 2xx
response with `{"malicious": false}` or `{"malicious": true}`. Requests with no
URLs or files do not call the scanner. An HTTP error, timeout, or invalid verdict
blocks by default. Setting `scanner_fail_closed: false` allows an unavailable
scanner to be bypassed but does not bypass local policy or malicious verdicts.

When a result is withheld, LiteLLM POSTs a JSON object with `quarantine_id`,
`context` (server, tool, key alias, key fingerprint, and team ID, when available),
`reasons`, and `payload` (original `texts` and `structuredContent`) to the review
webhook. The webhook should return 2xx only after accepting the event for review.
LiteLLM withholds the content even if the webhook is unset or delivery fails.
The client gets only a safe notice and a quarantine ID.

Use trusted, operator-controlled endpoints, preferably over HTTPS. They receive
unredacted samples and must enforce retention and access policies. The proxy
does not follow redirects for either endpoint or send proxy credentials with
these requests. This feature does not inspect native MCP binary or resource-link
blocks, monitor network activity inside an upstream tool, or provide a persistent
review queue or review UI.
