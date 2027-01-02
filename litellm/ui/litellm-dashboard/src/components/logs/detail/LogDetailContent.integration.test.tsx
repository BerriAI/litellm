import { RequestLogTimeZone } from "../request/RequestLogTimeZone";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { GuardrailJumpLink, LogDetailContent } from "./LogDetailContent";
import type { LogEntry } from "../types";
import { toast } from "@/lib/toast";

vi.mock("./sections/GuardrailViewer/GuardrailViewer", () => ({
  default: ({ data }: { data: unknown }) => <div data-testid="guardrail-viewer">{JSON.stringify(data)}</div>,
}));

const createLogEntry = (overrides: Partial<LogEntry> = {}): LogEntry =>
  ({
    request_id: "chatcmpl-test-id",
    api_key: "api-key",
    team_id: "team-id",
    model: "gpt-4",
    model_id: "gpt-4",
    call_type: "chat",
    spend: 0,
    total_tokens: 10,
    prompt_tokens: 5,
    completion_tokens: 5,
    startTime: "2025-11-14T00:00:00Z",
    endTime: "2025-11-14T00:00:01Z",
    cache_hit: "miss",
    request_duration_ms: 1000,
    messages: [{ role: "user", content: "hello" }],
    response: { choices: [{ message: { content: "hi" } }] },
    metadata: { status: "success" },
    request_tags: {},
    custom_llm_provider: "openai",
    api_base: "https://api.example.com",
    ...overrides,
  }) as LogEntry;

describe("LogDetailContent", () => {
  it("should render the component successfully", () => {
    render(<LogDetailContent logEntry={createLogEntry()} />);

    expect(screen.getByText("Request Details")).toBeInTheDocument();
  });

  it("should display Request Details with model, provider, and call type", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          model: "gpt-4o",
          custom_llm_provider: "anthropic",
          call_type: "completion",
        })}
      />,
    );

    expect(screen.getByText("gpt-4o")).toBeInTheDocument();
    expect(screen.getByText("anthropic")).toBeInTheDocument();
    expect(screen.getByText("completion")).toBeInTheDocument();
  });

  it("shows the requesting user's email and id in Request Details when the email is resolved", () => {
    render(
      <LogDetailContent logEntry={createLogEntry({ user: "106514937785257944828" })} userEmail="alice@example.com" />,
    );

    expect(screen.getByText("User")).toBeInTheDocument();
    expect(screen.getByText("alice@example.com")).toBeInTheDocument();
    expect(screen.getByText("106514937785257944828")).toBeInTheDocument();
  });

  it("falls back to the user id in Request Details when no email is resolved", () => {
    render(<LogDetailContent logEntry={createLogEntry({ user: "106514937785257944828" })} />);

    expect(screen.getByText("User")).toBeInTheDocument();
    expect(screen.getByText("106514937785257944828")).toBeInTheDocument();
  });

  it("omits the User row when the log has no internal user", () => {
    render(<LogDetailContent logEntry={createLogEntry({ user: undefined })} />);

    expect(screen.queryByText("User")).not.toBeInTheDocument();
  });

  it("should display error alert when request has failed", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "failure",
            error_information: {
              error_code: "rate_limit",
              error_message: "Too many requests",
              error_class: "RateLimitError",
            },
          },
        })}
      />,
    );

    expect(screen.getByText("Request Failed")).toBeInTheDocument();
    expect(screen.getByText("rate_limit")).toBeInTheDocument();
    expect(screen.getByText("Too many requests")).toBeInTheDocument();
  });

  it("should display provider_specific_fields in the error alert when present", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "failure",
            error_information: {
              error_code: "400",
              error_message:
                "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
              error_class: "ContentPolicyViolationError",
              provider_specific_fields: {
                innererror: {
                  code: "ContentFiltered",
                  content_filter_result: {
                    jailbreak: { filtered: true, detected: true },
                  },
                },
              },
            },
          },
        })}
      />,
    );

    const alert = screen.getByRole("alert");
    expect(within(alert).getByText("Request Failed")).toBeInTheDocument();
    expect(within(alert).getByText("Provider Details:")).toBeInTheDocument();
    expect(within(alert).getByText(/ContentFiltered/)).toBeInTheDocument();
    expect(within(alert).getByText(/"jailbreak"/)).toBeInTheDocument();
  });

  it("should display tags section when request_tags has entries", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          request_tags: { env: "prod", version: "1.0" },
        })}
      />,
    );

    expect(screen.getByText("Tags")).toBeInTheDocument();
    expect(screen.getByText("env: prod")).toBeInTheDocument();
    expect(screen.getByText("version: 1.0")).toBeInTheDocument();
  });

  it("should not display tags section when request_tags is empty", () => {
    render(<LogDetailContent logEntry={createLogEntry({ request_tags: {} })} />);

    expect(screen.queryByText("Tags")).not.toBeInTheDocument();
  });

  it("should display Metrics section with tokens and cost", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          prompt_tokens: 100,
          completion_tokens: 50,
          total_tokens: 150,
          spend: 0.002,
        })}
      />,
    );

    expect(screen.getByText("Metrics")).toBeInTheDocument();
    expect(screen.getAllByText("$0.00200000").length).toBeGreaterThanOrEqual(1);
  });

  it("shows reasoning tokens in Metrics when the usage breakout carries them", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "success",
            usage_object: { completion_tokens_details: { text_tokens: 32, reasoning_tokens: 224 } },
          },
        })}
      />,
    );

    expect(screen.getByText("Reasoning Tokens")).toBeInTheDocument();
    expect(screen.getByText("224")).toBeInTheDocument();
  });

  it("hides the reasoning metric when the breakout is absent or zero", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "success",
            usage_object: { completion_tokens_details: { text_tokens: 32, reasoning_tokens: 0 } },
          },
        })}
      />,
    );

    expect(screen.queryByText("Reasoning Tokens")).not.toBeInTheDocument();
  });

  describe("Batch Results section", () => {
    const batchCostEntry = (metadata: Record<string, unknown>) =>
      createLogEntry({
        request_id: "batch_abc123_batch_cost",
        call_type: "aretrieve_batch",
        metadata: { status: "success", ...metadata },
      });

    it("renders batch id, per-request outcome counts, and batch models for a batch cost row", () => {
      render(
        <LogDetailContent
          logEntry={batchCostEntry({
            batch_models: ["gemini-2.5-flash"],
            batch_successful_requests: 2,
            batch_failed_requests: 1,
          })}
        />,
      );

      expect(screen.getByText("Batch Results")).toBeInTheDocument();
      expect(screen.getByText("batch_abc123")).toBeInTheDocument();
      expect(screen.getByText("Successful Requests")).toBeInTheDocument();
      expect(screen.getByText("2")).toBeInTheDocument();
      expect(screen.getByText("Failed Requests")).toBeInTheDocument();
      expect(screen.getByText("1")).toBeInTheDocument();
      expect(screen.getByText("gemini-2.5-flash")).toBeInTheDocument();
    });

    it("still renders the batch id when a legacy row carries no counts", () => {
      render(<LogDetailContent logEntry={batchCostEntry({})} />);

      expect(screen.getByText("Batch Results")).toBeInTheDocument();
      expect(screen.getByText("batch_abc123")).toBeInTheDocument();
      expect(screen.queryByText("Successful Requests")).not.toBeInTheDocument();
    });

    it("never renders for a non-batch call type", () => {
      render(
        <LogDetailContent
          logEntry={createLogEntry({
            metadata: { status: "success", batch_successful_requests: 2, batch_failed_requests: 1 },
          })}
        />,
      );

      expect(screen.queryByText("Batch Results")).not.toBeInTheDocument();
    });
  });

  it("should show Input Tokens and Output Tokens for anthropic_messages when uncached text_tokens exist", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          call_type: "anthropic_messages",
          prompt_tokens: 34548,
          completion_tokens: 28,
          total_tokens: 34576,
          spend: 0.01107885,
          metadata: {
            status: "success",
            additional_usage_values: {
              prompt_tokens_details: { text_tokens: 3 },
              cache_read_input_tokens: 34462,
              cache_creation_input_tokens: 83,
            },
          },
        })}
      />,
    );

    expect(screen.getByText("Input Tokens")).toBeInTheDocument();
    expect(screen.getByText("Output Tokens")).toBeInTheDocument();
    expect(screen.getByText("3")).toBeInTheDocument();
    expect(screen.getByText("28")).toBeInTheDocument();
    // Combined TokenFlow line should not appear (would include "prompt tokens")
    expect(screen.queryByText(/prompt tokens \+ .* completion tokens/)).not.toBeInTheDocument();
  });

  describe("provider prompt cache token split (issue #32045)", () => {
    it("splits the Tokens summary into cache-miss, cache-hit and completion", () => {
      render(
        <LogDetailContent
          logEntry={createLogEntry({
            cache_hit: "false",
            prompt_tokens: 430798,
            completion_tokens: 47,
            total_tokens: 430845,
            metadata: {
              status: "success",
              usage_object: { prompt_tokens_details: { cached_tokens: 430464 } },
            },
          })}
        />,
      );

      expect(
        screen.getByText(
          /430,845 \[334 cache miss prompt tokens \+ 430,464 cache hit prompt tokens \+ 47 completion tokens\]/,
        ),
      ).toBeInTheDocument();
    });

    it("shows the plain Tokens summary for a request with no provider prompt cache hit", () => {
      render(
        <LogDetailContent
          logEntry={createLogEntry({
            cache_hit: "false",
            prompt_tokens: 100,
            completion_tokens: 50,
            total_tokens: 150,
            metadata: { status: "success" },
          })}
        />,
      );

      expect(screen.queryByText(/cache miss prompt tokens/)).not.toBeInTheDocument();
    });
  });

  it("should display ConfigInfoMessage when no messages, response, or error and not loading", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          messages: [],
          response: {},
          metadata: {},
        })}
      />,
    );

    expect(screen.getByText("Request/Response Data Not Available")).toBeInTheDocument();
  });

  it("should not display ConfigInfoMessage when isLoadingDetails is true even without data", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          messages: [],
          response: {},
          metadata: {},
        })}
        isLoadingDetails={true}
      />,
    );

    expect(screen.queryByText("Request/Response Data Not Available")).not.toBeInTheDocument();
  });

  it("should display loading state when isLoadingDetails is true", () => {
    render(<LogDetailContent logEntry={createLogEntry()} isLoadingDetails={true} />);

    expect(screen.getByText("Loading request & response data...")).toBeInTheDocument();
  });

  it("should switch the Request & Response body between the Pretty and JSON view modes", async () => {
    const user = userEvent.setup();
    render(<LogDetailContent logEntry={createLogEntry()} />);

    expect(screen.getByText("Request & Response")).toBeInTheDocument();
    expect(screen.getByText("Pretty")).toBeInTheDocument();
    expect(screen.getByText("JSON")).toBeInTheDocument();

    await user.click(screen.getByText("JSON"));
    expect(screen.getByRole("tab", { name: "Request" })).toBeInTheDocument();

    await user.click(screen.getByText("Pretty"));
    expect(screen.queryByRole("tab", { name: "Request" })).not.toBeInTheDocument();
  });

  it.each([
    ["Request", true],
    ["Response", true],
    ["Metadata", true],
    ["Request", false],
  ] as const)("copies %s through the fallback and reports its outcome (%s)", async (section, success) => {
    const user = userEvent.setup();
    const clipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, "clipboard");
    const execCommandDescriptor = Object.getOwnPropertyDescriptor(document, "execCommand");
    const writeText = vi.fn<(value: string) => boolean>().mockReturnValue(success);
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    Object.defineProperty(document, "execCommand", {
      configurable: true,
      value: (command: string) =>
        command === "copy" && writeText((document.activeElement as HTMLTextAreaElement).value),
    });
    vi.mocked(toast.success).mockClear();
    const log = createLogEntry();
    const expected = { Request: log.messages, Response: log.response, Metadata: log.metadata }[section];

    try {
      render(<LogDetailContent logEntry={log} />);
      if (section !== "Metadata") {
        await user.click(screen.getByRole("tab", { name: "JSON", exact: true }));
        await user.click(screen.getByRole("tab", { name: section, exact: true }));
      }
      const label = section === "Metadata" ? "Copy Metadata" : "Copy JSON";
      const button = screen.getByRole("button", { name: label, exact: true });
      await user.click(button);

      expect(writeText).toHaveBeenCalledWith(JSON.stringify(expected, null, 2));
      expect(button).toHaveAccessibleName(success ? "Copied!" : label);
      expect(toast.success).toHaveBeenCalledTimes(success ? 1 : 0);
    } finally {
      if (clipboardDescriptor) Object.defineProperty(navigator, "clipboard", clipboardDescriptor);
      if (execCommandDescriptor) Object.defineProperty(document, "execCommand", execCommandDescriptor);
      else Reflect.deleteProperty(document, "execCommand");
    }
  });

  it.each(["object", "serialized", "messages only", "null captures"])(
    "preserves request inspection and copying for classifier logs with %s data",
    async (shape) => {
      const user = userEvent.setup();
      const messages = [{ role: "user", content: "legacy classifier prompt" }];
      const request = {
        messages,
        temperature: 0.5,
        ...(shape === "null captures" ? { classifier_input: null, originating_request_masked: null } : {}),
      };
      const storedRequest = shape === "serialized" ? JSON.stringify(request) : request;
      const logEntry: Partial<LogEntry> = {
        call_type: "acompletion",
        messages,
        proxy_server_request: shape === "messages only" ? undefined : storedRequest,
        metadata: { status: "success", internal_call_origin: "autorouter_classifier" },
      };
      render(<LogDetailContent logEntry={createLogEntry(logEntry)} />);

      expect(screen.getByText("legacy classifier prompt")).toBeInTheDocument();
      expect(screen.queryByRole("region", { name: "Classifier input" })).not.toBeInTheDocument();
      await user.click(screen.getByRole("tab", { name: "JSON", exact: true }));
      await user.click(screen.getByRole("button", { name: "Copy JSON", exact: true }));
      expect(await navigator.clipboard.readText()).toBe(
        JSON.stringify(shape === "messages only" ? messages : request, null, 2),
      );
    },
  );

  it.each([
    ["classifier_input", "acompletion"],
    ["originating_request_masked", "acompletion"],
    ["classifier_input", "aresponses"],
    ["originating_request_masked", "responses"],
  ])("shows partial classifier audits when only %s is captured for %s", (field, callType) => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          call_type: callType,
          proxy_server_request: JSON.stringify({
            [field]: { messages: [{ role: "user", content: "captured prompt" }] },
          }),
          metadata: { status: "success", internal_call_origin: "autorouter_classifier" },
        })}
      />,
    );

    expect(screen.getByRole("region", { name: "Classifier input" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Originating request, credentials masked" })).toBeInTheDocument();
    expect(screen.getByText("Not captured or message logging disabled")).toBeInTheDocument();
    expect(screen.queryByText("Request & Response")).not.toBeInTheDocument();
  });

  it("should display Request and Response tabs when JSON view is selected", async () => {
    const user = userEvent.setup();
    render(<LogDetailContent logEntry={createLogEntry()} />);

    await user.click(screen.getByText("JSON"));

    expect(screen.getByRole("tab", { name: "Request" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Response" })).toBeInTheDocument();
  });

  it("should display response not available message when no response and Response tab is selected", async () => {
    const user = userEvent.setup();
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          response: {},
          metadata: { status: "success" },
        })}
      />,
    );

    await user.click(screen.getByText("JSON"));
    await user.click(screen.getByRole("tab", { name: "Response" }));

    expect(screen.getByText("Response data not available")).toBeInTheDocument();
  });

  it("should show a failed call's stored response next to its error in the JSON view", async () => {
    const user = userEvent.setup();
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          call_type: "call_mcp_tool",
          response: { content: [{ type: "text", text: "order 4417 is locked by the warehouse" }], is_error: true },
          metadata: {
            status: "failure",
            error_information: { error_message: "The MCP tool returned an error", error_class: "MCPToolResultError" },
          },
        })}
      />,
    );

    await user.click(screen.getByRole("tab", { name: "JSON", exact: true }));
    await user.click(screen.getByRole("tab", { name: "Response", exact: true }));

    const responsePanel = screen.getByRole("tabpanel", { name: "Response" });
    expect(within(responsePanel).getByText(/order 4417 is locked by the warehouse/)).toBeInTheDocument();
    expect(within(responsePanel).getByText(/MCPToolResultError/)).toBeInTheDocument();
  });

  it("should display Metadata section when metadata has keys", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: { status: "success", custom_key: "value" },
        })}
      />,
    );

    expect(screen.getByText("Metadata")).toBeInTheDocument();
  });

  it("should display IP address when requester_ip_address is present", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          requester_ip_address: "192.168.1.1",
        })}
      />,
    );

    expect(screen.getByText("192.168.1.1")).toBeInTheDocument();
  });

  it("shows Client OAuth token as the credential when the client's OAuth token was forwarded upstream", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({ metadata: { status: "success", used_client_oauth_token: true } })}
      />,
    );

    expect(screen.getByText("Credential")).toBeInTheDocument();
    expect(screen.getByText("Client OAuth token")).toBeInTheDocument();
    expect(screen.queryByText("Configured key")).not.toBeInTheDocument();
  });

  it("shows Configured key as the credential when the deployment's own API key was used", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({ metadata: { status: "success", used_client_oauth_token: false } })}
      />,
    );

    expect(screen.getByText("Credential")).toBeInTheDocument();
    expect(screen.getByText("Configured key")).toBeInTheDocument();
    expect(screen.queryByText("Client OAuth token")).not.toBeInTheDocument();
  });

  it("omits the Credential row for a log written before the credential was recorded", () => {
    render(<LogDetailContent logEntry={createLogEntry({ metadata: { status: "success" } })} />);

    expect(screen.queryByText("Credential")).not.toBeInTheDocument();
    expect(screen.queryByText("Client OAuth token")).not.toBeInTheDocument();
    expect(screen.queryByText("Configured key")).not.toBeInTheDocument();
  });

  it.each([
    { selection: "round_robin", label: "Round robin" },
    { selection: "session_affinity", label: "Session affinity" },
    { selection: "session_affinity_retry", label: "Session affinity (retry)" },
  ] as const)("shows the selected Kubernetes pod and routing mode", ({ selection, label }) => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "success",
            kubernetes_pod_routing: {
              service_host: "vllm-headless.ns.svc.cluster.local",
              pod_ip: "10.0.0.2",
              pod_count: 3,
              selection,
            },
          },
        })}
      />,
    );

    expect(screen.getByText("Pod")).toBeInTheDocument();
    expect(screen.getByText(`10.0.0.2 · ${label} · 3 pods`)).toBeInTheDocument();
  });

  it("omits the Pod row when routing metadata is absent", () => {
    render(<LogDetailContent logEntry={createLogEntry({ metadata: { status: "success" } })} />);

    expect(screen.queryByText("Pod")).not.toBeInTheDocument();
  });

  it("should display guardrail label when guardrail data exists", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "success",
            guardrail_information: {
              guardrail_name: "PII Filter",
              masked_entity_count: { PERSON: 2 },
            },
          },
        })}
      />,
    );

    expect(screen.getByText("PII Filter")).toBeInTheDocument();
    expect(screen.getByText("2 masked")).toBeInTheDocument();
  });

  it("should display a Response Cache 'Hit' tag when the response cache served the request", () => {
    render(<LogDetailContent logEntry={createLogEntry({ cache_hit: "True" })} />);

    expect(screen.getByText("Response Cache")).toBeInTheDocument();
    expect(screen.getByText("Hit")).toBeInTheDocument();
  });

  it("should show prompt cache tokens and no response-cache hit when only provider prompt caching occurred", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          cache_hit: "False",
          metadata: {
            status: "success",
            additional_usage_values: {
              cache_read_input_tokens: 34462,
              cache_creation_input_tokens: 83,
            },
          },
        })}
      />,
    );

    expect(screen.getByText("Prompt Cache Read Tokens")).toBeInTheDocument();
    expect(screen.getByText("34,462")).toBeInTheDocument();
    expect(screen.getByText("Prompt Cache Creation Tokens")).toBeInTheDocument();
    expect(screen.getByText("83")).toBeInTheDocument();
    expect(screen.getByText("Miss")).toBeInTheDocument();
    expect(screen.queryByText("Cache Hit")).not.toBeInTheDocument();
  });

  it("should display Prompt Cache Creation Tokens even when there are no cache read tokens", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          cache_hit: "None",
          metadata: {
            status: "success",
            additional_usage_values: {
              cache_read_input_tokens: 0,
              cache_creation_input_tokens: 83,
            },
          },
        })}
      />,
    );

    expect(screen.getByText("Prompt Cache Creation Tokens")).toBeInTheDocument();
    expect(screen.getByText("83")).toBeInTheDocument();
  });

  it("should link the Response Cache tooltip to the response caching docs", async () => {
    const user = userEvent.setup();
    render(<LogDetailContent logEntry={createLogEntry({ cache_hit: "True" })} />);

    expect(screen.getByText("Response Cache")).toBeInTheDocument();
    const infoIcons = screen.getAllByRole("img", { name: /info/i });
    expect(infoIcons).toHaveLength(1);
    await user.hover(infoIcons[0]);

    expect(await screen.findByRole("link", { name: "Docs" })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/proxy/caching",
    );
  });

  it("should link the prompt cache tooltips to the prompt caching docs", async () => {
    const user = userEvent.setup();
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          cache_hit: "None",
          metadata: {
            status: "success",
            additional_usage_values: { cache_read_input_tokens: 100 },
          },
        })}
      />,
    );

    expect(screen.getByText("Prompt Cache Read Tokens")).toBeInTheDocument();
    const infoIcons = screen.getAllByRole("img", { name: /info/i });
    expect(infoIcons).toHaveLength(1);
    await user.hover(infoIcons[0]);

    expect(await screen.findByRole("link", { name: "Docs" })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/completion/prompt_caching",
    );
  });

  it("should hide the Response Cache row when cache_hit is not a true/false value", () => {
    render(<LogDetailContent logEntry={createLogEntry({ cache_hit: "None" })} />);

    expect(screen.queryByText("Response Cache")).not.toBeInTheDocument();
  });

  it("should display the Cache Key next to the Response Cache result", () => {
    render(<LogDetailContent logEntry={createLogEntry({ cache_hit: "True", cache_key: "abc123cachekey" })} />);

    expect(screen.getByText("Cache Key")).toBeInTheDocument();
    expect(screen.getByText("abc123cachekey")).toBeInTheDocument();
  });

  it("should display a cache miss and Cache Key for the request that populates the response cache", () => {
    render(<LogDetailContent logEntry={createLogEntry({ cache_hit: "None", cache_key: "abc123cachekey" })} />);

    expect(screen.getByText("Response Cache")).toBeInTheDocument();
    expect(screen.getByText("Miss")).toBeInTheDocument();
    expect(screen.getByText("Cache Key")).toBeInTheDocument();
    expect(screen.getByText("abc123cachekey")).toBeInTheDocument();
  });

  it("should hide the Cache Key row when caching is off", () => {
    render(<LogDetailContent logEntry={createLogEntry({ cache_hit: "False", cache_key: "Cache OFF" })} />);

    expect(screen.getByText("Response Cache")).toBeInTheDocument();
    expect(screen.queryByText("Cache Key")).not.toBeInTheDocument();
  });

  it("should hide response cache metadata when caching is off and cache_hit is None", () => {
    render(<LogDetailContent logEntry={createLogEntry({ cache_hit: "None", cache_key: "Cache OFF" })} />);

    expect(screen.queryByText("Response Cache")).not.toBeInTheDocument();
    expect(screen.queryByText("Cache Key")).not.toBeInTheDocument();
  });

  it("should display LiteLLM Overhead when litellm_overhead_time_ms is in metadata", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "success",
            litellm_overhead_time_ms: 42.5,
          },
        })}
      />,
    );

    expect(screen.getByText("LiteLLM Overhead")).toBeInTheDocument();
    expect(screen.getByText("42.50 ms")).toBeInTheDocument();
  });

  it("should not display LiteLLM Overhead when litellm_overhead_time_ms is absent from metadata", () => {
    render(<LogDetailContent logEntry={createLogEntry({ metadata: { status: "success" } })} />);

    expect(screen.queryByText("LiteLLM Overhead")).not.toBeInTheDocument();
  });

  const retriesItem = () => screen.getByText("Retries").parentElement as HTMLElement;

  it("should display attempted_retries / max_retries for Retries when attempted_retries > 0", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({ metadata: { status: "success", attempted_retries: 2, max_retries: 3 } })}
      />,
    );

    expect(within(retriesItem()).getByText("2 / 3")).toBeInTheDocument();
  });

  it("should display a 'None' tag for Retries when attempted_retries is 0", () => {
    render(<LogDetailContent logEntry={createLogEntry({ metadata: { status: "success", attempted_retries: 0 } })} />);

    expect(within(retriesItem()).getByText("None")).toBeInTheDocument();
  });

  it("should display '-' for Retries when attempted_retries is absent from metadata", () => {
    render(<LogDetailContent logEntry={createLogEntry({ metadata: { status: "success" } })} />);

    expect(within(retriesItem()).getByText("-")).toBeInTheDocument();
  });

  it("renders the same start and end instants with the selected zone and accurate offset", () => {
    vi.stubEnv("TZ", "America/Chicago");
    try {
      const detail = <LogDetailContent logEntry={createLogEntry()} />;
      const view = render(<RequestLogTimeZone.Provider value="UTC">{detail}</RequestLogTimeZone.Provider>);
      expect(screen.getByText("2025-11-14T00:00:00.000Z")).toBeInTheDocument();
      expect(screen.getByText("2025-11-14T00:00:01.000Z")).toBeInTheDocument();
      view.rerender(<RequestLogTimeZone.Provider value="local">{detail}</RequestLogTimeZone.Provider>);
      expect(screen.getByText("2025-11-13T18:00:00.000-06:00")).toBeInTheDocument();
      expect(screen.getByText("2025-11-13T18:00:01.000-06:00")).toBeInTheDocument();
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("should display Vector Store Requests when vector store data exists", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          metadata: {
            status: "success",
            vector_store_request_metadata: [
              {
                query: "test query",
                vector_store_id: "vs-123",
                custom_llm_provider: "openai",
                start_time: 1700000000,
                end_time: 1700000001,
                vector_store_search_response: { data: [], search_query: "test" },
              },
            ],
          },
        })}
      />,
    );

    expect(screen.getByText("Vector Store Requests")).toBeInTheDocument();
  });

  it("should display provider as dash when custom_llm_provider is absent", () => {
    render(
      <LogDetailContent
        logEntry={createLogEntry({
          custom_llm_provider: undefined,
        })}
      />,
    );

    const descriptions = screen.getByText("Provider").parentElement as HTMLElement;
    expect(descriptions).toBeInTheDocument();
    expect(within(descriptions).getByText("-")).toBeInTheDocument();
  });
});

describe("GuardrailJumpLink", () => {
  it.each([
    [["success", "success"], "text-success", "\u2713"],
    [["success", "guardrail_flagged"], "text-warning", "\u26A0"],
    [["guardrail_flagged", "guardrail_intervened"], "text-destructive", "\u2717"],
  ])("styles %j as %s", (statuses, expectedClass, glyph) => {
    render(<GuardrailJumpLink guardrailEntries={statuses.map((s) => ({ guardrail_status: s }))} />);

    const pill = screen.getByText(/2 guardrails evaluated/);
    expect(pill).toHaveClass(expectedClass);
    expect(pill).toHaveTextContent(glyph);
  });

  it.each([
    [["success", "not_run"], "text-success", "\u2713"],
    [["guardrail_intervened", "not_run"], "text-destructive", "\u2717"],
  ])("ignores not_run when styling %j as %s", (statuses, expectedClass, glyph) => {
    render(<GuardrailJumpLink guardrailEntries={statuses.map((s) => ({ guardrail_status: s }))} />);

    const pill = screen.getByText(/1 guardrail evaluated, 1 not run/);
    expect(pill).toHaveClass(expectedClass);
    expect(pill).toHaveTextContent(glyph);
  });

  it("renders an all not_run request as neutral rather than passed", () => {
    render(<GuardrailJumpLink guardrailEntries={[{ guardrail_status: "not_run" }]} />);

    const pill = screen.getByText(/0 guardrails evaluated, 1 not run/);
    expect(pill).toHaveClass("text-muted-foreground");
    expect(pill).not.toHaveTextContent("\u2713");
  });
});
