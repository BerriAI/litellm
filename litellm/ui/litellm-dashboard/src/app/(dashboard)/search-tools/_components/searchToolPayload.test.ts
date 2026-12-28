import { describe, expect, it } from "vitest";
import { buildSearchToolPayload } from "./searchToolPayload";

const minimal = { search_tool_name: "tool", search_provider: "perplexity" };

describe("buildSearchToolPayload", () => {
  it("nests the provider under litellm_params", () => {
    expect(buildSearchToolPayload(minimal).litellm_params.search_provider).toBe("perplexity");
  });

  it("leaves every optional param undefined so it never reaches the wire body", () => {
    expect(JSON.stringify(buildSearchToolPayload(minimal))).toBe(
      '{"search_tool_name":"tool","litellm_params":{"search_provider":"perplexity"}}',
    );
  });

  it("builds only the params a form actually collects", () => {
    expect(buildSearchToolPayload(minimal)).toStrictEqual({
      search_tool_name: "tool",
      litellm_params: {
        search_provider: "perplexity",
        api_key: undefined,
        input_cost_per_query: undefined,
      },
      search_tool_info: undefined,
    });
  });

  it("nests a custom cost per query under litellm_params so the proxy prices the tool with it", () => {
    expect(JSON.stringify(buildSearchToolPayload({ ...minimal, input_cost_per_query: 0.05 }))).toBe(
      '{"search_tool_name":"tool","litellm_params":{"search_provider":"perplexity","input_cost_per_query":0.05}}',
    );
  });

  it("keeps a zero cost per query, since a free tool is a real price and not an unset one", () => {
    expect(buildSearchToolPayload({ ...minimal, input_cost_per_query: 0 }).litellm_params.input_cost_per_query).toBe(0);
  });

  it("sends an explicit null when the cost per query is cleared, so an edit removes the old price", () => {
    expect(JSON.stringify(buildSearchToolPayload({ ...minimal, input_cost_per_query: null }))).toBe(
      '{"search_tool_name":"tool","litellm_params":{"search_provider":"perplexity","input_cost_per_query":null}}',
    );
  });

  it("passes an api key through untouched", () => {
    expect(buildSearchToolPayload({ ...minimal, api_key: "sk-secret" }).litellm_params.api_key).toBe("sk-secret");
  });

  it("keeps an explicitly emptied api key as an empty string, so the backend clears it", () => {
    expect(buildSearchToolPayload({ ...minimal, api_key: "" }).litellm_params.api_key).toBe("");
  });

  it("wraps a description in search_tool_info", () => {
    expect(buildSearchToolPayload({ ...minimal, description: "finds things" }).search_tool_info).toStrictEqual({
      description: "finds things",
    });
  });

  it("drops search_tool_info for an empty description", () => {
    expect(buildSearchToolPayload({ ...minimal, description: "" }).search_tool_info).toBeUndefined();
  });

  it("keeps the stored settings the edit form does not show when the provider stays the same", () => {
    const stored = {
      search_provider: "litellm_proxy",
      api_base: "https://proxy.example.com",
      search_tool_name: "remote-tavily",
      api_key: "sk-stored",
      input_cost_per_query: 0.01,
    };
    const edited = {
      search_tool_name: "tool",
      search_provider: "litellm_proxy",
      api_key: "sk-stored",
      input_cost_per_query: 0.02,
    };
    const expected = { ...stored, input_cost_per_query: 0.02 };

    expect(buildSearchToolPayload(edited, stored).litellm_params).toStrictEqual(expected);
  });

  it("drops the stored settings when the edit switches to another provider", () => {
    const stored = {
      search_provider: "litellm_proxy",
      api_base: "https://proxy.example.com",
      search_tool_name: "remote",
    };

    expect(JSON.stringify(buildSearchToolPayload({ ...minimal, api_key: "sk-new" }, stored).litellm_params)).toBe(
      '{"search_provider":"perplexity","api_key":"sk-new"}',
    );
  });

  it("sends the same wire body with an api key and a description as it did before the params were pruned", () => {
    expect(
      JSON.stringify(buildSearchToolPayload({ ...minimal, api_key: "sk-secret", description: "finds things" })),
    ).toBe(
      '{"search_tool_name":"tool","litellm_params":{"search_provider":"perplexity","api_key":"sk-secret"},"search_tool_info":{"description":"finds things"}}',
    );
  });
});
