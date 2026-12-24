import { describe, expect, it } from "vitest";
import { modelUsageExample } from "./modelUsageExample";

const BASE_URL = "https://proxy.example.com";

describe("modelUsageExample", () => {
  it("posts a decision model to /v1/systemone on the proxy", () => {
    const example = modelUsageExample("decisions", BASE_URL, "jev-latest", "Authorization");
    expect(example).toContain('"https://proxy.example.com/v1/systemone"');
    expect(example).toContain('"model": "jev-latest"');
    expect(example).toContain('"type": "noul"');
    expect(example).not.toContain("chat.completions");
  });

  it("sends the key in the header the proxy reads keys from", () => {
    expect(modelUsageExample("decisions", BASE_URL, "jev-latest", "Authorization")).toContain(
      'headers={"Authorization": "Bearer your_api_key"}',
    );
    expect(modelUsageExample("decisions", BASE_URL, "jev-latest", "X-Litellm-Key")).toContain(
      'headers={"X-Litellm-Key": "Bearer your_api_key"}',
    );
  });

  it("posts an extraction model to /v1/extraction with typed fields", () => {
    const example = modelUsageExample("extraction", BASE_URL, "clairic", "X-Litellm-Key");
    expect(example).toContain('"https://proxy.example.com/v1/extraction"');
    expect(example).toContain('headers={"X-Litellm-Key": "Bearer your_api_key"}');
    expect(example).toContain('"model": "clairic"');
    expect(example).toContain('"fields": {');
    expect(example).not.toContain("chat.completions");
    expect(example).not.toContain("/v1/systemone");
  });

  it("posts a rerank model to /rerank with a query and documents instead of a chat call", () => {
    const example = modelUsageExample("rerank", BASE_URL, "example-reranker", "X-Litellm-Key");
    expect(example).toContain('"https://proxy.example.com/rerank"');
    expect(example).toContain('headers={"X-Litellm-Key": "Bearer your_api_key"}');
    expect(example).toContain('"model": "example-reranker"');
    expect(example).toContain('"query":');
    expect(example).toContain('"documents": [');
    expect(example).not.toContain("chat.completions");
    expect(example).not.toContain("messages");
  });

  it("escapes quotes in a rerank model name so the snippet stays valid Python", () => {
    expect(modelUsageExample("rerank", BASE_URL, 'team"model', "Authorization")).toContain('"model": "team\\"model"');
  });

  it("keeps the chat completions example for every other mode", () => {
    for (const mode of ["chat", null, undefined]) {
      const example = modelUsageExample(mode, BASE_URL, "gpt-5.5", "Authorization");
      expect(example).toContain("client.chat.completions.create(");
      expect(example).toContain('base_url="https://proxy.example.com"');
      expect(example).toContain('model="gpt-5.5"');
      expect(example).not.toContain("/v1/systemone");
      expect(example).not.toContain("/v1/extraction");
    }
  });

  it("escapes quotes in a model name so the snippet stays valid Python", () => {
    expect(modelUsageExample("decisions", BASE_URL, 'team"model', "Authorization")).toContain(
      '"model": "team\\"model"',
    );
    expect(modelUsageExample("chat", BASE_URL, 'team"model', "Authorization")).toContain('model="team\\"model"');
  });
});
