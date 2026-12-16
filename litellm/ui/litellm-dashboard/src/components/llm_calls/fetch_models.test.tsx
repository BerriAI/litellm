import { beforeEach, describe, expect, it, vi } from "vitest";
import { modelAvailableCall, modelHubCall } from "@/components/networking";
import { fetchAutoRouterModels, fetchAvailableModels, fetchAvailableModelsForTeam } from "./fetch_models";

vi.mock("@/components/networking", () => ({
  modelAvailableCall: vi.fn(),
  modelHubCall: vi.fn(),
}));

const modelAvailableCallMock = vi.mocked(modelAvailableCall);
const modelHubCallMock = vi.mocked(modelHubCall);

describe("fetchAvailableModelsForTeam", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("requests the models scoped to the team so team-only BYOK models are included", async () => {
    modelAvailableCallMock.mockResolvedValue({
      data: [{ id: "all-proxy-models" }, { id: "openai/*" }, { id: "gpt-5-mini" }, { id: "openai/*" }],
    });

    const models = await fetchAvailableModelsForTeam("token", "team-123");

    expect(modelAvailableCallMock).toHaveBeenCalledWith("token", "", "", false, "team-123");
    expect(models).toEqual([{ model_group: "gpt-5-mini" }, { model_group: "openai/*" }]);
  });

  it("returns an empty list when the team has no models", async () => {
    modelAvailableCallMock.mockResolvedValue({ data: [] });

    expect(await fetchAvailableModelsForTeam("token", "team-123")).toEqual([]);
  });
});

describe("fetchAvailableModels", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("retains provider identity without inventing it for an unknown route", async () => {
    modelHubCallMock.mockResolvedValue({
      data: [
        { model_group: "direct", providers: ["anthropic"] },
        { model_group: "mixed", providers: ["bedrock", "anthropic"] },
        { model_group: "unknown", providers: null },
      ],
    });
    expect(await fetchAvailableModels("token")).toEqual([
      { model_group: "direct", providers: ["anthropic"] },
      { model_group: "mixed", providers: ["bedrock", "anthropic"] },
      { model_group: "unknown" },
    ]);
  });

  it("carries the reasoning capabilities the model hub reports for each group", async () => {
    modelHubCallMock.mockResolvedValue({
      data: [
        { model_group: "smart", mode: "chat", supports_reasoning: true, supported_reasoning_efforts: ["low", "high"] },
        { model_group: "plain", mode: "chat", supports_reasoning: false },
      ],
    });

    expect(await fetchAvailableModels("token")).toEqual([
      { model_group: "plain", mode: "chat" },
      { model_group: "smart", mode: "chat", supports_reasoning: true, supported_reasoning_efforts: ["low", "high"] },
    ]);
  });

  it("carries only explicitly supported Fast capabilities, not accepted speed parameters", async () => {
    modelHubCallMock.mockResolvedValue({
      data: [
        { model_group: "fast", supports_fast_mode: true },
        { model_group: "blocked", supports_fast_mode: false },
        { model_group: "missing", supports_speed: true },
        { model_group: "unknown", supports_fast_mode: null },
      ],
    });
    expect(await fetchAvailableModels("token")).toEqual([
      { model_group: "blocked" },
      { model_group: "fast", supports_fast_mode: true },
      { model_group: "missing" },
      { model_group: "unknown" },
    ]);
  });

  it("preserves absent, unknown, empty, and explicit effort capability states", async () => {
    modelHubCallMock.mockResolvedValue({
      data: [
        { model_group: "absent", supports_reasoning: true },
        { model_group: "unknown", supports_reasoning: true, supported_reasoning_efforts: null },
        { model_group: "empty", supports_reasoning: true, supported_reasoning_efforts: [] },
        { model_group: "known", supports_reasoning: true, supported_reasoning_efforts: ["low"] },
      ],
    });

    expect(await fetchAvailableModels("token")).toEqual([
      { model_group: "absent", supports_reasoning: true },
      { model_group: "empty", supports_reasoning: true, supported_reasoning_efforts: [] },
      { model_group: "known", supports_reasoning: true, supported_reasoning_efforts: ["low"] },
      { model_group: "unknown", supports_reasoning: true, supported_reasoning_efforts: null },
    ]);
  });

  it.each([
    ["an error payload in place of the list", { data: { error: "no access" } }],
    ["a missing data key", {}],
    ["no body at all", undefined],
  ])("returns an empty list on %s rather than throwing", async (_label, response) => {
    modelHubCallMock.mockResolvedValue(response);

    expect(await fetchAvailableModels("token")).toEqual([]);
  });
});

describe("fetchAutoRouterModels", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("lists the destination team's model groups, including team BYOK models, with their capabilities", async () => {
    modelHubCallMock.mockResolvedValue({
      data: [{ model_group: "team-byok", supports_reasoning: true, supported_reasoning_efforts: ["low"] }],
    });

    expect(await fetchAutoRouterModels("token", "destination")).toEqual([
      { model_group: "team-byok", supports_reasoning: true, supported_reasoning_efforts: ["low"] },
    ]);
    expect(modelHubCallMock).toHaveBeenCalledWith("token", "destination");
    expect(modelAvailableCallMock).not.toHaveBeenCalled();
  });

  it("leaves out A2A agents and the proxy-wide sentinel, which cannot be saved as tier models", async () => {
    modelHubCallMock.mockResolvedValue({
      data: [
        { model_group: "all-proxy-models" },
        { model_group: "team-byok", providers: ["anthropic"] },
        { model_group: "a2a/support-agent", mode: "chat", providers: ["a2a"] },
      ],
    });

    expect(await fetchAutoRouterModels("token", "destination")).toEqual([
      { model_group: "team-byok", providers: ["anthropic"] },
    ]);
  });

  it("lists nothing without a team and propagates a failed team listing", async () => {
    expect(await fetchAutoRouterModels("token", null)).toEqual([]);
    expect(modelHubCallMock).not.toHaveBeenCalled();
    modelHubCallMock.mockRejectedValueOnce(new Error("team catalog unavailable"));
    await expect(fetchAutoRouterModels("token", "destination")).rejects.toThrow("team catalog unavailable");
  });
});

it("retains explicit native search support without assuming it for unknown models", async () => {
  modelHubCallMock.mockResolvedValue({
    data: [
      { model_group: "search", supports_web_search: true },
      { model_group: "plain", supports_web_search: false },
      { model_group: "unknown" },
    ],
  });
  expect(await fetchAvailableModels("token")).toEqual([
    { model_group: "plain" },
    { model_group: "search", supports_web_search: true },
    { model_group: "unknown" },
  ]);
});

it("carries the endpoints a model group serves so decision models can be told apart", async () => {
  modelHubCallMock.mockResolvedValue({
    data: [
      { model_group: "luna", mode: "chat", supported_endpoints: ["/v1/responses", "/v1/decisions"] },
      { model_group: "plain", mode: "chat", supported_endpoints: null },
    ],
  });
  expect(await fetchAvailableModels("token")).toEqual([
    { model_group: "luna", mode: "chat", supported_endpoints: ["/v1/responses", "/v1/decisions"] },
    { model_group: "plain", mode: "chat" },
  ]);
});
