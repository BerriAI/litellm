import { describe, expect, it } from "vitest";

import {
  buildVectorStoreLitellmParams,
  parseLitellmParams,
  toVectorStoreEditValues,
  vectorStoreEditSchema,
} from "./vector_store_info_utils";

describe("vector store info utilities", () => {
  it("parses object-shaped LiteLLM parameters and rejects other JSON shapes", () => {
    expect(parseLitellmParams('{"api_base":"https://milvus.example"}')).toStrictEqual({
      api_base: "https://milvus.example",
    });
    expect(parseLitellmParams("[]")).toStrictEqual({});
    expect(parseLitellmParams("not-json")).toStrictEqual({});
  });

  it("normalizes the provider and never restores a redacted API key into the form", () => {
    expect(
      toVectorStoreEditValues({
        vector_store_id: "books",
        custom_llm_provider: "Milvus",
        litellm_credential_name: null,
        litellm_params: {
          api_base: "https://milvus.example",
          api_key: "********",
          litellm_embedding_model: "text-embedding-3-small",
        },
        created_at: "2024-01-01T00:00:00Z",
        updated_at: "2024-01-01T00:00:00Z",
      }),
    ).toMatchObject({
      custom_llm_provider: "milvus",
      litellm_credential_name: null,
      api_base: "https://milvus.example",
      api_key: "",
      embedding_model: "text-embedding-3-small",
    });
  });

  it("omits a blank API key while building Milvus parameters", () => {
    expect(
      buildVectorStoreLitellmParams({
        vector_store_id: "books",
        custom_llm_provider: "milvus",
        api_base: "https://milvus.example",
        api_key: "",
        embedding_model: "text-embedding-3-small",
      }),
    ).toStrictEqual({
      api_base: "https://milvus.example",
      litellm_embedding_model: "text-embedding-3-small",
    });
  });

  it("allows inherited Milvus fields and omits a blank endpoint from the update", () => {
    const input = {
      vector_store_id: "books",
      custom_llm_provider: "milvus",
      api_base: " ",
      embedding_model: "text-embedding-3-small",
    };

    expect(buildVectorStoreLitellmParams(vectorStoreEditSchema.parse(input))).toStrictEqual({
      litellm_embedding_model: "text-embedding-3-small",
    });
  });
});
